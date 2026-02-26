# Origin: new file for this project; compatible with Lab 2/Lab 3 nvhls flow structure.
# Minimal Catapult project/solution bootstrap used by nvhls_exec.tcl.

if {![info exists env(TOP_NAME)]} {
  set env(TOP_NAME) design_top
}

project new $env(TOP_NAME) -overwrite
solution new "$env(TOP_NAME).v1"
solution options defaults
