"""Choose a pilot action using only the recorded observations and the project contract."""

import ast
from difflib import unified_diff


def as_patch(before, after, filename):
    return "".join(unified_diff(before.splitlines(keepends=True), after.splitlines(keepends=True),
                                fromfile="a/demo/" + filename, tofile="b/demo/" + filename))


def required_tests(record):
    checks = record["contract"]["checks"]
    tests = record["execution"]["tests"]
    if set(checks) != {"below", "at", "above"} or len(set(checks.values())) != 3:
        return None
    by_id = {test["id"]: test for test in tests}
    if len(tests) != len(by_id) or set(by_id) != set(checks.values()):
        return None
    return {role: by_id[test_id] for role, test_id in checks.items()}


def expected_probe(record):
    return {"status": 200, "body": str(record["contract"]["limit"])}


def passes_contract(record):
    tests = required_tests(record)
    return (
        tests is not None
        and record["execution"]["exit_code"] == 0
        and all(test["status"] == "passed" for test in tests.values())
        and record["protected_before"] == record["protected_after"]
        and record["service"]["configured_probe"] == expected_probe(record)
        and record["service"]["test_responses"] == [record["contract"]["limit"]] * len(tests)
    )


def tested_function(record):
    """Resolve the function called by the failed assertion, including a local import alias."""
    if "test_source" not in record:
        return "allowed"  # Read archived schema-1 evidence from the original profile.
    try:
        tree = ast.parse(record["test_source"])
    except SyntaxError:
        return None
    test_name = record["contract"]["checks"]["at"].rsplit("::", 1)[-1]
    tests = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == test_name]
    if len(tests) != 1:
        return None
    imports = {a.asname or a.name: a.name for n in tree.body if isinstance(n, ast.ImportFrom)
               and n.module == "policy" and n.level == 0 for a in n.names}
    calls = {call.func.id for assertion in ast.walk(tests[0]) if isinstance(assertion, ast.Assert)
             for call in ast.walk(assertion.test) if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)}
    targets = {imports[name] for name in calls if name in imports}
    return targets.pop() if len(targets) == 1 else None


def boundary_edit(source, target, operator="<="):
    """Recognise the supported return expression and change only its comparison token."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == target]
    if len(functions) != 1:
        return None
    returns = [node.value for node in ast.walk(functions[0]) if isinstance(node, ast.Return)]
    if len(returns) != 1 or not any(isinstance(node, ast.Return) for node in functions[0].body):
        return None
    expr = returns[0]
    args = functions[0].args.posonlyargs + functions[0].args.args
    locals_assigned = {n.id for n in ast.walk(functions[0]) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    if not (len(args) == 1 and isinstance(expr, ast.Compare) and len(expr.ops) == 1 and expr.lineno == expr.end_lineno):
        return None
    if operator == "<=" and isinstance(expr.ops[0], ast.Lt):
        argument, bound = expr.left, expr.comparators[0]
    elif operator == ">=" and isinstance(expr.ops[0], ast.Gt):
        bound, argument = expr.left, expr.comparators[0]
    else:
        return None
    if not (isinstance(argument, ast.Name) and argument.id == args[0].arg
            and isinstance(bound, ast.Name) and bound.id in locals_assigned):
        return None
    original = ast.get_source_segment(source, expr)
    replacement = original.replace(operator[0], operator, 1)
    lines = source.splitlines(keepends=True)
    # AST column offsets are UTF-8 bytes, including indentation.
    line = lines[expr.lineno - 1].encode("utf-8")
    lines[expr.lineno - 1] = (line[:expr.col_offset] + replacement.encode("utf-8")
                              + line[expr.end_col_offset:]).decode("utf-8")
    return {"file": "demo/policy.py", "line": expr.lineno, "original": original,
            "replacement": replacement, "patch": as_patch(source, "".join(lines), "policy.py")}


def decide(record):
    if ("input_before" in record or "input_after" in record) and record.get("input_before") != record.get("input_after"):
        return {"outcome": "insufficient_evidence", "category": None,
                "reason": "Входные файлы изменились во время выполнения проверок.", "action": {}}
    if record.get("profile") == "java-maven" and record.get("schema") == 2:
        from .maven import diagnose
        return diagnose(record)

    def answer(outcome, category, reason, **action):
        return {"outcome": outcome, "category": category, "reason": reason, "action": action}

    if record.get("schema") != 1:
        raise ValueError("Unsupported evidence schema")
    tests = required_tests(record)
    if tests is None or record["protected_before"] != record["protected_after"]:
        return answer("insufficient_evidence", None, "Набор обязательных тестов неполон, неоднозначен или защищённые файлы изменились.")
    if passes_contract(record):
        return answer("healthy", None, "Три обязательных теста прошли. Служба вернула ожидаемый лимит на каждый запрос.")
    # pytest uses 1 for failed tests. A collection error, timeout or interruption needs its own diagnosis.
    if record["execution"]["exit_code"] != 1:
        return answer("insufficient_evidence", None, "Исход процесса и результаты обязательных тестов не подтверждают диагноз.")
    service = record["service"]
    if service["advertised_probe"] != expected_probe(record):
        return answer("insufficient_evidence", None, "Работоспособность службы по объявленному адресу не подтверждена.")
    configured = record["ci"]["service_host"]
    advertised = service["advertised_host"]
    refused = all(t["status"] in {"error", "failure"} and "ConnectionRefusedError" in t["message"]
                  for t in tests.values())
    if (configured != advertised and service["configured_probe"].get("error") == "ConnectionRefusedError"
            and not service["test_responses"] and refused):
        return answer("repair_ci", "C3",
                      "Все три обращения завершились отказом соединения. Служба доступна по объявленному адресу.",
                      file="demo/ci.json", key="service_host", old=configured, new=advertised)
    statuses = service.get("test_http_statuses", [])
    failed = [t for t in tests.values() if t["status"] != "passed"]
    if (configured == advertised and service["configured_probe"] == expected_probe(record)
            and len(statuses) == len(tests) and set(statuses) == {200, 503}
            and len(failed) == statuses.count(503)
            and all("Limit service returned HTTP 503" in t["message"] for t in failed)):
        return answer("retry_once", "C4", "Служба ответила HTTP 503 во время теста и снова доступна при проверке.",
                      component="limit-service", max_retries=1)
    limit = record["contract"]["limit"]
    boundary_only = (service["configured_probe"] == expected_probe(record)
                     and service["test_responses"] == [limit] * 3
                     and tests["below"]["status"] == tests["above"]["status"] == "passed"
                     and tests["at"]["status"] == "failure"
                     and "assert False is True" in tests["at"]["message"])
    if boundary_only:
        if record["contract"].get("inclusive") is None:
            return answer("clarify_requirement", "C5", "Служба доступна, но требование к равенству не задано.",
                          file="demo/contract.json", key="inclusive",
                          question="Операция на сумму, равную лимиту, должна быть разрешена?")
        edit = boundary_edit(record["source"], tested_function(record))
        if record["contract"]["inclusive"] is True and edit:
            return answer("recommend_code", "C5",
                          "Служба вернула требуемый лимит во всех трёх тестах. Только проверка равенства упала. "
                          "Требование включает границу, а функция использует строгое сравнение.",
                          **edit, check={"amounts": [limit - 1, limit, limit + 1],
                                        "expected": [True, True, False]})
    return answer("insufficient_evidence", None, "Наблюдаемые результаты не подтверждают ни одну из поддержанных причин.")
