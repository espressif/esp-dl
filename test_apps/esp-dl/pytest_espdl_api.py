import pytest
from pytest_embedded import Dut


@pytest.mark.target("esp32p4")
@pytest.mark.target("esp32s3")
@pytest.mark.target("esp32s31")
@pytest.mark.target("esp32")
@pytest.mark.target("esp32c5")
@pytest.mark.env("esp32p4")
@pytest.mark.env("esp32s3")
@pytest.mark.env("esp32s31")
@pytest.mark.env("esp32")
@pytest.mark.env("esp32c5")
@pytest.mark.config("Gemm")
def test_model_common(dut: Dut) -> None:
    dut.expect_exact("Press ENTER to see the list of tests.")
    dut.write("[api]")
    dut.expect_unity_test_output(timeout=1000)
    api_count = len(dut.testsuite.testcases)
    dut.expect_exact("Enter next test, or 'enter' to see menu")
    dut.write("[op]")
    dut.expect_unity_test_output(timeout=1000)
    assert (
        len(dut.testsuite.testcases) > api_count
    ), "Expected at least one [op] Unity test case to run"
