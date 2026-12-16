# rail-track-geometry
Railway track geometry reconstruction from RTK GNSS and IMU measurements

# scripts 
1. test_gnss_logger.py

read GnssLogger output file and gives a short statistics about its content

2. analyze_gnss_fixes.py

analyze GNSS data. Start and end epochs, number of positions and accuracy by providers

3. plot_gnss_trajectory.py

convert GNSS positions to Hungarian EOV, plot trajectory and analyze position gaps

4. test_eov_transform.py

test transformation to Hungarian EOV.

5. test_trajectory.py

build trajectory class from GNSS data

6. test_curvature.py

estimate curvature by fitting circle or 2nd order polynom

7. test_curvature_windows.py

estimate curvature for different window lengths

8. test_curvature_segmentation.py

build trajectory class, segment by curvature, initial geometric fitting 
   
9. test_alignment.py

test a synthetic alignment

10. test_alignment_projection.py

test point projection to synthetic alignment

11. test_alignment_fit.py

build trajectroy class, segment by curvature, independent adaptive fitting, fit G1 continues alignment

itt hagytam abba, start és end szelvénnyszám közé kéne szűrni
