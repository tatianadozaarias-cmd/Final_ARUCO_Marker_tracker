Final_ARUCO_Marker_tracker
==========================

Notes
-----
- 2026-01-23: Updated `franka_marker_tracker/aruco_servo_bridge_v2` to fix ArUco
  orientation flip ambiguity. The marker normal is forced to face the camera
  (180 deg flip when needed), which stabilizes roll/pitch alignment and prevents
  drift when the marker is flat on a table.
