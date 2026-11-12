program chk
  use pan_state
  implicit none
  type(state_data) :: ldata
  character*100 s
  integer*8 c
  character*200 arg
  call get_command_argument(1,arg)
  s = trim(arg)
  call initialise_panphasia(ldata)
  c = -999
  call validate_descriptor(ldata, s, -1, c)
  print '(i0)', c
end program
