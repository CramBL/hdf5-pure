from hdf5_pure_scripts.release import set_lock_versions

LOCK = """\
[[package]]
name = "hdf5-pure"
version = "0.48.0"
dependencies = [
 "hdf5-pure-core",
]

[[package]]
name = "hdf5-pure-core"
version = "0.48.0"

[[package]]
name = "hdf5-pure-fuzz"
version = "0.0.0"
"""


def test_set_lock_versions_sets_each_recorded_package():
    updated = set_lock_versions(LOCK, "0.49.0", ["hdf5-pure", "hdf5-pure-core"])
    assert updated == LOCK.replace('version = "0.48.0"', 'version = "0.49.0"')


def test_set_lock_versions_skips_a_package_the_lock_does_not_record():
    assert set_lock_versions(LOCK, "0.49.0", ["hdf5-pure-io"]) == LOCK


def test_set_lock_versions_keeps_a_name_that_extends_a_released_one():
    updated = set_lock_versions(LOCK, "0.49.0", ["hdf5-pure"])
    assert 'name = "hdf5-pure-core"\nversion = "0.48.0"' in updated
    assert 'name = "hdf5-pure-fuzz"\nversion = "0.0.0"' in updated
