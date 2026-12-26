"""Where things lie. A test or a helper asks here, so that it can stand in any folder: nothing else counts the folders above a file."""
from pathlib import Path

HELPERS = Path(__file__).resolve().parent  # what tests share: Python helpers, `fixtures/`, `data/`, and the programs that run in an engine
TESTS = HELPERS.parents[1]  # `fixtures/` of the tests of the interface, which some tests here read as well
ROOT = TESTS.parent  # the checkout
FOLDERS = [HELPERS, *sorted({test.parent for test in HELPERS.parent.glob("*/test_*.py")})]  # all that tests import from one another
