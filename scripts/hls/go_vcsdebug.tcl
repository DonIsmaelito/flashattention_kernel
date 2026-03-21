# Adapted from Lab 2
set env(RUN_SCVERIFY) 4
source $env(HLS_SCRIPTS)/nvhls_exec.tcl

namespace eval nvhls {
}
nvhls::run
