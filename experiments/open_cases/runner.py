"""Run a single named pilot test and record its actual unittest outcome."""
import sys
import xml.etree.ElementTree as ET


def run(case):
    name = "test_" + sys.argv[1]
    result = case(name).run()
    if result.testsRun != 1:
        sys.exit("Expected one executed test")
    suite = ET.Element("testsuite", tests="1")
    test = ET.SubElement(suite, "testcase", classname=case.__name__, name=name)
    if result.errors:
        ET.SubElement(test, "error").text = result.errors[0][1]
    elif result.failures:
        ET.SubElement(test, "failure").text = result.failures[0][1]
    elif result.skipped or result.expectedFailures:
        ET.SubElement(test, "skipped")
    elif not result.wasSuccessful():
        ET.SubElement(test, "error").text = "Unexpected unittest outcome"
    ET.ElementTree(suite).write("report.xml", encoding="utf-8")
    if len(test):
        sys.exit(test[0].text or "Required test skipped")
