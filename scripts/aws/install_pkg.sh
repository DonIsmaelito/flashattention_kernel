#!/usr/bin/env bash
# Origin: copied from Lab 2/Lab 3 scripts/aws/install_pkg.sh.

cd ~/
git clone https://github.com/aws/aws-fpga.git
sudo apt-get install -y git-lfs
sudo apt-get install -y jq

cd ~/aws-fpga
source hdk_setup.sh

echo ""
echo "Download any other dependencies if you see any errors after sourcing hdk_setup.sh."
echo ""
