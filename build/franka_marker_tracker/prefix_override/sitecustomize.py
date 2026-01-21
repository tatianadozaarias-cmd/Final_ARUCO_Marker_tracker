import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/posedetection/franka_marker_tracker/install/franka_marker_tracker'
