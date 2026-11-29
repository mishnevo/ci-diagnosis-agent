import os
from http.client import HTTPConnection


def allowed(amount: int) -> bool:
    connection = HTTPConnection(os.environ["LIMIT_SERVICE"], timeout=2)
    try:
        connection.request("GET", "/limit")
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"Limit service returned HTTP {response.status}")
        limit = int(response.read())
    finally:
        connection.close()
    return amount <= limit
