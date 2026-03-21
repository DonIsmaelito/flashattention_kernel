# testbench/Makefile — Build unit testbenches for all anomaly detection modules
#
# Requires Catapult HLS environment (CATAPULT_HOME set).
# Uses the same build infrastructure as src/FlashAttnKernel/Makefile.

REPO_TOP ?= $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)
HLS_SCRIPTS ?= $(REPO_TOP)/scripts/hls

include $(HLS_SCRIPTS)/Makefile_src

CFLAGS += -I$(REPO_TOP)/src/FlashAttnKernel
LOGFILE = build.log

TESTS = tb_circular_buffer tb_embedding tb_classification \
        tb_tier1 tb_trigger_fsm tb_window_to_attention

all: $(TESTS)

tb_%: tb_%.cpp
	$(CC) -o $@ $(CFLAGS) $(USER_FLAGS) $< $(BOOSTLIBS) $(LIBS) > $(LOGFILE) 2>&1

run_all: $(TESTS)
	@pass=0; fail=0; \
	for t in $(TESTS); do \
		echo "=== Running $$t ==="; \
		if ./$$t; then \
			pass=$$((pass + 1)); \
		else \
			fail=$$((fail + 1)); \
			echo "FAILED: $$t"; \
		fi; \
		echo ""; \
	done; \
	echo "=== Results: $$pass passed, $$fail failed ==="

clean:
	rm -f $(TESTS) *.o *.log *.vcd

.PHONY: all run_all clean
