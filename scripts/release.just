set lazy

import "h5p-dev.just"
set working-directory := ".."

default:
    @{{ quote(just_executable()) }} --list release

# Set VERSION in the manifests and the changelog, and package. Commits nothing.
prepare VERSION *ARGS: ensure-h5p-dev
    {{ H5P_DEV }} release prepare {{ VERSION }} {{ ARGS }}

# Commit the prepared release on its branch, prompt, then push it and open the pull request.
pr VERSION: ensure-h5p-dev
    {{ H5P_DEV }} release pr {{ VERSION }}

# Publish the manifest's version from master: crates.io, the tag, the GitHub release. Resumable.
publish *ARGS: ensure-h5p-dev
    {{ H5P_DEV }} release publish {{ ARGS }}
