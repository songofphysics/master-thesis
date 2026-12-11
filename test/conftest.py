import pytest

from cvqnn import device as dv


def pytest_addoption(parser):
    parser.addoption("--device", default="cpu", help="cpu, gpu or auto: where the tests run")


@pytest.fixture(scope="session")
def dev(request):
    return dv.select_device(request.config.getoption("--device"))


@pytest.fixture
def gen(dev):
    return dv.make_generator(1234, dev)
