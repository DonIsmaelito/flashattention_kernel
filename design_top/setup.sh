#!/usr/bin/env bash
# Origin: adapted from Lab 2/Lab 3 design_top/setup.sh intent (env setup for AWS flow).

export REPO_TOP=$(realpath ../)
export SRC_HOME=$(realpath ../src/)
export HLS_HOME=$(realpath ../hls/)
export AWS_HOME=$(realpath ./)

echo "REPO_TOP is set to ${REPO_TOP}"
echo "SRC_HOME is set to ${SRC_HOME}"
echo "HLS_HOME is set to ${HLS_HOME}"
echo "AWS_HOME is set to ${AWS_HOME}"

module load ${REPO_TOP}/scripts/hls/catapult.module
export VG_GNU_PACKAGE=/cad/synopsys/vcs_gnu_package/S-2021.09/gnu_9/linux
if [ -f /cad/synopsys/vcs_gnu_package/S-2021.09/gnu_9/linux/source_me.sh ]; then
  source /cad/synopsys/vcs_gnu_package/S-2021.09/gnu_9/linux/source_me.sh
else
  echo \"Note: source_me.sh not found; source_me.csh is available in this environment.\"
fi
