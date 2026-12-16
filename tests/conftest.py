"""Keep compiler caches inside pytest's temporary area."""
import os
import pytest


@pytest.fixture(scope='session',autouse=True)
def isolated_native_cache(tmp_path_factory):
    old=os.environ.get('LSCI_REALTIME_CACHE')
    os.environ['LSCI_REALTIME_CACHE']=str(tmp_path_factory.mktemp('compiler-cache'))
    yield
    if old is None:os.environ.pop('LSCI_REALTIME_CACHE',None)
    else:os.environ['LSCI_REALTIME_CACHE']=old
