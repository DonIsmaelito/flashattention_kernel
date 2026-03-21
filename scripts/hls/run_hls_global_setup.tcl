
if {![info exists env(TOP_NAME)]} {
  set env(TOP_NAME) design_top
}

project new $env(TOP_NAME) -overwrite
solution new "$env(TOP_NAME).v1"
solution options defaults
