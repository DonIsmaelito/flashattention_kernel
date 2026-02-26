# Origin: adapted from Lab 3 src/GBModule/Makefile.
LOGFILE = build.log
CFLAGS = -DHLS_ALGORITHMICC
DEBUG_FLAG = -DDEBUG_LEVEL=5
REPO_TOP ?= $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/../..)
HLS_SCRIPTS ?= $(REPO_TOP)/scripts/hls/

include $(HLS_SCRIPTS)/Makefile_src

.PHONY: all run

all: sim_test run

run:
	./sim_test

sim_test: $(wildcard *.h) $(wildcard *.cpp)
	$(CC) -o sim_test $(CFLAGS) $(USER_FLAGS) $(wildcard *.cpp) $(BOOSTLIBS) $(LIBS) > $(LOGFILE) 2>&1

sim_test_debug: $(wildcard *.h) $(wildcard *.cpp)
	$(CC) -o sim_test $(CFLAGS) $(DEBUG_FLAG) $(USER_FLAGS) $(wildcard *.cpp) $(BOOSTLIBS) $(LIBS) > $(LOGFILE) 2>&1
