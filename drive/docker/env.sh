# Source this to use the portable rootless Docker in this directory:
#   . drive/docker/env.sh
_DIR=$(cd "$(dirname "${BASH_SOURCE:-$0}")" && pwd)
export DOCKER_HOST="unix://$_DIR/runtime/docker.sock"
export PATH="$_DIR/bin:$PATH"