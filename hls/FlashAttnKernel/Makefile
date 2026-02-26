# Origin: adapted from Lab 2/Lab 3 HLS project Makefile pattern.
REPO_TOP ?= $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/../..)
export REPO_TOP
export TOP_NAME ?= FlashAttnKernel
export SRC_PATH ?= $(REPO_TOP)/src
HLS_SCRIPTS ?= $(REPO_TOP)/scripts/hls

include $(HLS_SCRIPTS)/Makefile_hls
