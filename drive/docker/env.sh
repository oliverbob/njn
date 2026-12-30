# Source this to use the portable rootless Docker in this directory:
#   . drive/docker/env.sh                          # production profile
#   SOPHIA_DOCKER_PROFILE=local . drive/docker/env.sh
_DIR=$(cd "$(dirname "${BASH_SOURCE:-$0}")" && pwd)
PROFILE="${SOPHIA_DOCKER_PROFILE:-production}"
export SOPHIA_DOCKER_PROFILE="$PROFILE"
export DOCKER_HOST="unix://$_DIR/runtime/$PROFILE/docker.sock"
export PATH="$_DIR/bin:$PATH"