#!/usr/bin/env python3
"""
ROS (Noetic) loop closure detection node of UniLGL for a LiDAR odometry, e.g. CTE-MLO
(https://github.com/shenhm516/CTE-MLO).

The node builds its keyframes from the two usual outputs of a LiDAR odometry, published once per scan with the
same stamp: `cloud_registered` (sensor_msgs/PointCloud2 with x, y, z, intensity: the scan in the odometry frame)
and `Odometry` (nav_msgs/Odometry: the body pose in the odometry frame). The scans of `~keyframe_interval`
seconds are accumulated and expressed in the body frame of the last one, whose pose is announced on
`loop_keyframe` (geometry_msgs/PoseStamped), so that the pose graph uses the same keyframes.

Every keyframe is turned into BEV images, described by the UniLGL network and
matched against the keyframes older than `~min_time_gap`. A candidate is registered in 6 DoF by the UniLGL local feature
matching and GNC solver, then refined by point-to-plane ICP (the GNC pose alone is about 0.8 m off on MCD). Wrong
matches are rejected by the ICP fitness and by requiring ICP to stay close to the GNC pose: the
fitness alone cannot be strict, since it is bounded by the overlap of the two keyframes, which is
small when a FOV-limited LiDAR revisits a place in the opposite direction. Accepted loops are
published on `loop_closure_pose` (geometry_msgs/PoseWithCovarianceStamped), in the format expected by
the pose graph of CTE-MLO (script/pgo/pgo.py):
    header.stamp    = stamp of the query keyframe
    header.frame_id = stamp of the matched (db) keyframe, written as "secs.nsecs"
    pose            = query body frame expressed in the db body frame
    covariance      = ordered (rotation, translation), i.e. the GTSAM Pose3 tangent order

Run it with the Python environment of UniLGL, with `open3d` added and rospy importable; a CUDA device is
required:
    python ros/unilgl_ros.py _fov_lim:=true _body_to_bev_rpy:="[180, 0, 0]"
The node keeps every keyframe it has received: restart it for each run of the odometry.
"""
import os
import sys
import queue
import threading
import traceback
from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation as R

UNILGL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, UNILGL_ROOT)  # model/, eval_utils/

BEV_PARAMS = {'pc_range': 40, 'res': 0.4, 'blur_size': 25, 'median_size': 3, 'high_intensity_threshold': 0.995}
PCD_VOXEL_SIZE = 0.1   # resolution of the keyframe clouds used for the 3D registration
MATCH_THRESHOLD = 0.2  # local feature distance, as in the UniLGL evaluation
MIN_BEV_PIXELS = 50    # an emptier BEV image is not worth describing
ICP_VOXEL_SIZE = 0.2
ICP_MAX_CORR_DISTS = (2.0, 0.5)  # coarse to fine; fitness and RMSE are those of the last one
ICP_MAX_ITERATION = 10  # per stage
ICP_NORMAL_KNN = 20     # neighbors used for the normals of the db cloud


def stamp_str(stamp):
    return f"{stamp.secs}.{stamp.nsecs:09d}"


def skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def registration_covariance(points_query, points_db, T_db_query, sigma_floor):
    """
    Covariance of the point-to-point registration T_db_query in the tangent (rotation, translation)
    of T_db_query * Exp(xi), from the residuals of the inlier pairs. (None, None) if the pairs do
    not constrain the 6 DoF.
    """
    Rm, t = T_db_query[:3, :3], T_db_query[:3, 3]
    residuals = points_query @ Rm.T + t - points_db
    n = points_query.shape[0]
    sigma2 = max(np.sum(residuals**2) / max(3 * n - 6, 1), sigma_floor**2)

    info = np.zeros((6, 6))
    for a in points_query:
        J = np.hstack((-skew(a), np.eye(3)))
        info += J.T @ J
    if np.linalg.cond(info) > 1e10:
        return None, None
    return sigma2 * np.linalg.inv(info), np.sqrt(sigma2)


class KeyframeAssembler:
    """
    ROS-free: accumulates the registered scans of an odometry into keyframes.

    Scans (points in the odometry frame) and poses (body in the odometry frame) are paired by their stamp
    and may arrive in any order relative to each other. A keyframe ends at the scan closest to `interval`
    seconds after the previous keyframe; its points are those of the scans since then, in the body frame of
    that last scan. One pose per scan is expected: num_poses of a keyframe is the number of poses received
    for its time span, to be compared with num_scans to tell that scans were lost on the way.
    """
    MAX_POSES = 4096  # poses waiting for their scan, far more than the delay between the two topics

    def __init__(self, interval=1.0, max_wait=5.0):
        self.interval = interval
        self.max_wait = max_wait  # s of data a keyframe may wait for its pose before it is given up
        self.lock = threading.Lock()
        self.warnings = deque()   # texts for the caller to log
        self._reset_scans()
        self._reset_poses()

    def _reset_poses(self):
        self.poses = {}           # stamp -> (time, R (3x3), t (3,)), in arrival order
        self.newest_pose_time = None
        self.scanless_since = None  # pose time from which no scan has been received

    def _reset_scans(self):
        self.pending = deque()    # (stamp, time, points) not yet assigned to a keyframe
        self.accumulated = []     # points of the scans of the keyframe being built
        self.start_time = None    # time and stamp of the scan that ended the previous keyframe
        self.start_stamp = None
        self.last_scan_time = None
        self.scan_gaps = deque(maxlen=21)
        self.scan_period = 0.0    # median of the last gaps: a few lost scans do not change it

    def add_scan(self, stamp, time, points_world):
        """stamp: hashable identifying the scan, time: the same in seconds, points_world: (N, 4)."""
        with self.lock:
            if self.last_scan_time is not None:
                if time < self.last_scan_time - self.interval:
                    self.warnings.append("scan stamps went backwards: restarting the keyframe accumulation")
                    self._reset_scans()
                elif time > self.last_scan_time:
                    self.scan_gaps.append(time - self.last_scan_time)
                    self.scan_period = float(np.median(self.scan_gaps))
            self.last_scan_time = time if self.last_scan_time is None else max(time, self.last_scan_time)
            self.scanless_since = None
            self.pending.append((stamp, time, points_world))
            return self._assemble()

    def add_pose(self, stamp, time, rotation, translation):
        """Pose of the body in the odometry frame of the scan with the same stamp."""
        with self.lock:
            if self.newest_pose_time is not None and time < self.newest_pose_time - self.interval:
                self._reset_poses()
            if self.scanless_since is None:
                self.scanless_since = time
            elif time - self.scanless_since > self.max_wait:
                self.warnings.append(f"odometry received for {self.max_wait:.0f} s without any scan "
                                     "(is cloud_registered published?)")
                self.scanless_since = time
            self.poses[stamp] = (time, rotation, translation)
            while len(self.poses) > self.MAX_POSES:
                del self.poses[next(iter(self.poses))]
            self.newest_pose_time = time if self.newest_pose_time is None else max(time, self.newest_pose_time)
            return self._assemble()

    def _assemble(self):
        """Returns the list of keyframes completed by the data received so far, as dicts with stamp, time,
        points (N, 4, body frame), rotation, translation, num_scans and num_poses."""
        keyframes = []
        while self.pending:
            stamp, time, points = self.pending[0]
            if self.start_time is None:
                # The first scan only sets the time origin: every keyframe holds the scans received after
                # the one that ended the previous keyframe.
                self.start_time, self.start_stamp = time, stamp
                for old in [k for k, (t, _, _) in self.poses.items() if t < time]:
                    del self.poses[old]
                self.pending.popleft()
                continue
            if time - self.start_time < self.interval - 0.5 * min(self.scan_period, self.interval):
                self.accumulated.append(points)
                self.pending.popleft()
                continue
            # This scan should end the keyframe: it needs its pose.
            if stamp not in self.poses:
                if self.newest_pose_time is not None and self.newest_pose_time > time + self.scan_period:
                    # A clearly later pose is here (some odometries step back by a fraction of a scan):
                    # the one of this scan was lost. Let the next scan end the keyframe.
                    if time - self.start_time > self.interval + self.max_wait:
                        self.warnings.append(f"no odometry with the stamp of a scan for {self.max_wait:.0f} s: dropping "
                                             "the scans (do Odometry and cloud_registered carry the same stamps?)")
                        self._reset_scans()
                        break
                    self.warnings.append("no odometry with the stamp of a scan: keyframe extended by one scan")
                    self.accumulated.append(points)
                    self.pending.popleft()
                    continue
                if self.pending[-1][1] - time > self.max_wait:
                    self.warnings.append(f"no odometry received for {self.max_wait:.0f} s of scans: "
                                         "dropping them (is the Odometry topic right?)")
                    self._reset_scans()
                break
            _, rotation, translation = self.poses[stamp]
            self.accumulated.append(points)
            self.pending.popleft()
            points_world = np.concatenate(self.accumulated)
            points_body = np.empty_like(points_world, dtype=np.float32)
            points_body[:, :3] = (points_world[:, :3].astype(np.float64) - translation) @ rotation
            points_body[:, 3] = points_world[:, 3]
            # Both topics are received in the order of the scans: the poses received after the one of the
            # previous keyframe, up to the one of this scan, are those of the scans of this keyframe (the
            # stamps cannot tell, since they may step back).
            consumed = []
            for pose_stamp in self.poses:
                consumed.append(pose_stamp)
                if pose_stamp == stamp:
                    break
            num_poses = len(consumed)
            if self.start_stamp in consumed:  # first keyframe: its origin scan is not part of it
                num_poses -= consumed.index(self.start_stamp) + 1
            keyframes.append({'stamp': stamp, 'time': time, 'points': points_body, 'rotation': rotation,
                              'translation': translation, 'num_scans': len(self.accumulated),
                              'num_poses': num_poses})
            self.accumulated = []
            self.start_time, self.start_stamp = time, stamp
            for old in consumed:
                del self.poses[old]
        return keyframes


class Keyframe:
    def __init__(self, stamp_key, time, bev, pcd):
        self.stamp_key = stamp_key
        self.time = time
        self.bev = bev  # (2, H, W) uint8: height-density image, intensity image
        self.pcd = pcd  # (N, 4) float32 in the BEV frame (shifted by -pc_range in x if fov_lim)


class UniLGLLoopDetector:
    """ROS-free core: feed keyframe clouds with add_keyframe(), get the verified loops back."""

    def __init__(self, checkpoint, fov_lim=False, R_bev_body=np.eye(3), min_time_gap=30.0,
                 top_k=1, desc_dist_thres=1.0, min_inliers=50,
                 icp_refine=True, icp_fitness_thres=0.2, icp_rmse_thres=0.3,
                 icp_max_correction=(2.0, 5.0),
                 sigma_floor=0.1, use_patchwork=False, device='cuda'):
        import torch
        from model.lidar_dual_vit import LDModel_CLS
        from eval_utils.utils import interpolate
        from eval_utils.utils_6dof import do_localization_all_gnc_faiss_gpu
        from pcd_utils import voxel_filter, getBEV
        self.torch = torch
        self.interpolate = interpolate
        self.do_localization = do_localization_all_gnc_faiss_gpu
        self.voxel_filter = voxel_filter
        self.getBEV = getBEV

        self.device = device
        self.model = LDModel_CLS(vit_pretrain=None, cls_token_proj=False, with_cp=False)
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        self.model.load_state_dict(state['state_dict'], strict=True)
        self.model.to(device).eval()

        self.fov_lim = fov_lim
        # FOV-limited LiDAR: the sensor sits on the edge of the BEV image instead of its center.
        self.x_max_ind = 200 if fov_lim else 100
        self.R_bev_body = np.asarray(R_bev_body, dtype=np.float64)
        self.min_time_gap = min_time_gap
        self.top_k = top_k
        self.desc_dist_thres = desc_dist_thres
        self.min_inliers = min_inliers
        self.icp_refine = icp_refine
        self.icp_fitness_thres = icp_fitness_thres
        self.icp_rmse_thres = icp_rmse_thres
        self.icp_max_correction = icp_max_correction  # (m, deg) between the GNC and the ICP poses
        self.sigma_floor = sigma_floor
        self.use_patchwork = use_patchwork

        self.keyframes = []
        self.descs = np.empty((1024, self.model.global_feat_dim), dtype=np.float32)
        self.faiss_handle = None

    def make_keyframe(self, stamp_key, time, points_body):
        """points_body: (N, 4) x, y, z, intensity in the body frame. None if the BEV is too empty."""
        pc_range = BEV_PARAMS['pc_range']
        points = points_body[np.isfinite(points_body).all(axis=1)].astype(np.float32)
        points[:, :3] = points[:, :3] @ self.R_bev_body.T.astype(np.float32)
        if self.fov_lim:
            points[:, 0] -= pc_range
        points = points[(np.abs(points[:, :3]) < pc_range).all(axis=1)]
        if points.shape[0] == 0:
            return None

        pcd = np.ascontiguousarray(self.voxel_filter(points, PCD_VOXEL_SIZE), dtype=np.float32)
        img, img_intensity = self.getBEV(self.voxel_filter(pcd, BEV_PARAMS['res']), **BEV_PARAMS)
        if np.count_nonzero(img) < MIN_BEV_PIXELS:
            return None
        return Keyframe(stamp_key, time, np.stack((img, img_intensity)), pcd)

    def bev_tensor(self, bev):
        x = self.torch.from_numpy(bev).to(self.device).float() / 256.0
        return x.repeat_interleave(3, dim=0).unsqueeze(0)  # (1, 6, H, W)

    def verify(self, query, query_x, query_local_feat, db):
        """6-DoF registration of the query keyframe on a db keyframe, both in their BEV frames."""
        torch = self.torch
        db_x = self.bev_tensor(db.bev)
        with torch.no_grad():
            _, db_local_feat, _ = self.model(db_x, return_local_feats=True)
            local_feat = torch.cat((query_local_feat, db_local_feat), dim=0)
            interp_local_feat = self.interpolate(local_feat.flatten(0, 1)).permute(0, 2, 3, 1)
        H, query_inliers, db_inliers, inlier_ratio, self.faiss_handle = self.do_localization(
            query_x[0], db_x[0], query.pcd, db.pcd, interp_local_feat[0:2], interp_local_feat[2:4],
            self.x_max_ind, self.x_max_ind, threshold=MATCH_THRESHOLD, use_patchwork=self.use_patchwork,
            return_inliers=True, gpu_index_handle=self.faiss_handle)
        if H is None:
            return None, np.zeros((0, 3)), np.zeros((0, 3)), 0.0
        T = np.eye(4)
        T[:3, :] = H
        return T, np.asarray(query_inliers).reshape(-1, 3), np.asarray(db_inliers).reshape(-1, 3), inlier_ratio

    def to_open3d(self, keyframe):
        import open3d as o3d
        points = keyframe.pcd[:, :3].astype(np.float64)
        points[:, 0] += (self.x_max_ind - 100) * BEV_PARAMS['res']  # undo the FOV-limited shift
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(points)
        return cloud.voxel_down_sample(ICP_VOXEL_SIZE)

    def refine(self, query, db, T_init):
        """Coarse-to-fine point-to-plane ICP of the query cloud on the db cloud, both in their BEV frames."""
        import open3d as o3d
        reg = o3d.pipelines.registration
        query_cloud, db_cloud = self.to_open3d(query), self.to_open3d(db)
        db_cloud.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(ICP_NORMAL_KNN))
        T = T_init
        for max_corr_dist in ICP_MAX_CORR_DISTS:
            result = reg.registration_icp(
                query_cloud, db_cloud, max_corr_dist, T, reg.TransformationEstimationPointToPlane(),
                reg.ICPConvergenceCriteria(max_iteration=ICP_MAX_ITERATION))
            T = result.transformation
        return np.array(T), result.fitness, result.inlier_rmse

    def add_keyframe(self, stamp_key, time, points_body):
        """
        Insert a keyframe in the database and look for loops with the older ones.

        Returns a list with one dict per verified candidate: db_stamp_key, desc_dist, num_inliers,
        inlier_ratio, accepted and, as far as the verification went, T_db_query (4x4, body frames),
        cov (6x6, rotation then translation), sigma (m), and from the ICP fitness, rmse (m) and
        correction (m, deg) of the GNC pose.
        """
        torch = self.torch
        query = self.make_keyframe(stamp_key, time, points_body)
        if query is None:
            return []
        query_x = self.bev_tensor(query.bev)
        with torch.no_grad():
            _, query_local_feat, query_desc = self.model(query_x, return_local_feats=True)
        query_desc = query_desc[0].cpu().numpy()

        # Keyframes arrive in time order, so the candidates are a prefix of the database.
        num_cand = 0
        while num_cand < len(self.keyframes) and self.keyframes[num_cand].time <= time - self.min_time_gap:
            num_cand += 1

        results = []
        if num_cand > 0:
            dists = np.sum((self.descs[:num_cand] - query_desc)**2, axis=1)
            for db_idx in np.argsort(dists)[:self.top_k]:
                if dists[db_idx] > self.desc_dist_thres:
                    break
                db = self.keyframes[db_idx]
                T_bev, query_inliers, db_inliers, inlier_ratio = self.verify(query, query_x, query_local_feat, db)
                result = {'db_stamp_key': db.stamp_key, 'desc_dist': float(dists[db_idx]),
                          'num_inliers': query_inliers.shape[0], 'inlier_ratio': float(inlier_ratio),
                          'accepted': False}
                if T_bev is not None and query_inliers.shape[0] >= self.min_inliers:
                    result['accepted'] = True
                    if self.icp_refine:
                        T_gnc = T_bev
                        T_bev, result['fitness'], result['rmse'] = self.refine(query, db, T_gnc)
                        correction = np.linalg.inv(T_gnc) @ T_bev
                        result['correction'] = (np.linalg.norm(correction[:3, 3]),
                                                np.rad2deg(R.from_matrix(correction[:3, :3]).magnitude()))
                        result['accepted'] = (result['fitness'] >= self.icp_fitness_thres and
                                              result['rmse'] <= self.icp_rmse_thres and
                                              result['correction'][0] <= self.icp_max_correction[0] and
                                              result['correction'][1] <= self.icp_max_correction[1])
                    # From the BEV frames (rotated body frames) back to the body frames.
                    T_bev_body = np.eye(4)
                    T_bev_body[:3, :3] = self.R_bev_body
                    result['T_db_query'] = T_bev_body.T @ T_bev @ T_bev_body
                    result['cov'], result['sigma'] = registration_covariance(
                        query_inliers @ self.R_bev_body, db_inliers @ self.R_bev_body,
                        result['T_db_query'], self.sigma_floor)
                    result['accepted'] = result['accepted'] and result['cov'] is not None
                results.append(result)
                if result['accepted']:
                    break

        if len(self.keyframes) == self.descs.shape[0]:
            self.descs = np.concatenate((self.descs, np.empty_like(self.descs)))
        self.descs[len(self.keyframes)] = query_desc
        self.keyframes.append(query)
        return results


POINT_FIELD_DTYPES = {1: 'i1', 2: 'u1', 3: 'i2', 4: 'u2', 5: 'i4', 6: 'u4', 7: 'f4', 8: 'f8'}


def cloud_msg_to_xyzi(msg):
    """sensor_msgs/PointCloud2 -> (N, 4) float32 array x, y, z, intensity (0 if there is none)."""
    endian = '>' if msg.is_bigendian else '<'
    fields = {f.name: f for f in msg.fields if f.name in ('x', 'y', 'z', 'intensity')}
    dtype = np.dtype({'names': list(fields),
                      'formats': [endian + POINT_FIELD_DTYPES[f.datatype] for f in fields.values()],
                      'offsets': [f.offset for f in fields.values()],
                      'itemsize': msg.point_step})
    cloud = np.frombuffer(msg.data, dtype=dtype, count=msg.width * msg.height)
    points = np.zeros((cloud.shape[0], 4), dtype=np.float32)
    for i, name in enumerate(('x', 'y', 'z', 'intensity')):
        if name in fields:
            points[:, i] = cloud[name]
    return points


def main():
    import rospy
    from sensor_msgs.msg import PointCloud2
    from nav_msgs.msg import Odometry
    from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped

    rospy.init_node('unilgl_loop')
    checkpoint = os.path.expanduser(rospy.get_param(
        '~checkpoint', os.path.join(UNILGL_ROOT, 'runs/UniLGL/checkpoint_epoch_19.pth.tar')))
    # Rotation (roll, pitch, yaw in degrees) from the odometry body frame to a frame with x forward
    # and z up, in which the BEV images are rendered.
    body_to_bev_rpy = rospy.get_param('~body_to_bev_rpy', [0.0, 0.0, 0.0])
    detector = UniLGLLoopDetector(
        checkpoint,
        fov_lim=rospy.get_param('~fov_lim', False),
        R_bev_body=R.from_euler('xyz', body_to_bev_rpy, degrees=True).as_matrix(),
        min_time_gap=rospy.get_param('~min_time_gap', 30.0),
        top_k=rospy.get_param('~top_k', 1),
        desc_dist_thres=rospy.get_param('~desc_dist_thres', 1.0),
        min_inliers=rospy.get_param('~min_inliers', 50),
        icp_refine=rospy.get_param('~icp_refine', True),
        icp_fitness_thres=rospy.get_param('~icp_fitness_thres', 0.2),
        icp_rmse_thres=rospy.get_param('~icp_rmse_thres', 0.3),
        icp_max_correction=(rospy.get_param('~icp_max_correction_trans', 2.0),
                            rospy.get_param('~icp_max_correction_rot', 5.0)),
        sigma_floor=rospy.get_param('~sigma_floor', 0.1),
        use_patchwork=rospy.get_param('~use_patchwork', False))
    assembler = KeyframeAssembler(interval=rospy.get_param('~keyframe_interval', 1.0))
    keyframe_queue = queue.Queue(maxsize=100)  # keyframes waiting for the detector

    pub_keyframe = rospy.Publisher('loop_keyframe', PoseStamped, queue_size=100)
    pub_loop = rospy.Publisher('loop_closure_pose', PoseWithCovarianceStamped, queue_size=100)

    def dispatch(keyframes, frame_id):
        """Announce the new keyframes and queue them for the detector. Called from the subscriber threads,
        which must stay fast. frame_id: the odometry frame."""
        while assembler.warnings:
            rospy.logwarn_throttle_identical(5.0, "UniLGL loop: " + assembler.warnings.popleft())
        for keyframe in keyframes:
            # One odometry message and one cloud per scan are expected: fewer clouds means a thinner keyframe.
            if keyframe['num_scans'] < keyframe['num_poses']:
                rospy.logwarn_throttle(5.0, "UniLGL loop: keyframe %s built from %d scans, but %d odometry messages "
                                       "were received over the same time: clouds were lost on the way"
                                       % (stamp_str(keyframe['stamp']), keyframe['num_scans'], keyframe['num_poses']))
            msg = PoseStamped()
            msg.header.stamp = keyframe['stamp']
            msg.header.frame_id = frame_id
            msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = keyframe['translation']
            (msg.pose.orientation.x, msg.pose.orientation.y,
             msg.pose.orientation.z, msg.pose.orientation.w) = R.from_matrix(keyframe['rotation']).as_quat()
            pub_keyframe.publish(msg)
            try:
                keyframe_queue.put_nowait(keyframe)
            except queue.Full:
                rospy.logwarn_throttle(5.0, "UniLGL loop: the detector is too slow, keyframes are skipped")

    def cloud_callback(msg):
        dispatch(assembler.add_scan(msg.header.stamp, msg.header.stamp.to_sec(), cloud_msg_to_xyzi(msg)),
                 msg.header.frame_id)

    def odom_callback(msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        dispatch(assembler.add_pose(msg.header.stamp, msg.header.stamp.to_sec(),
                                    R.from_quat([q.x, q.y, q.z, q.w]).as_matrix(), np.array([p.x, p.y, p.z])),
                 msg.header.frame_id)

    def detect(keyframe):
        stamp = keyframe['stamp']
        # The database assumes keyframes in time order: a stamp going backwards is a new run (e.g. the bag
        # was replayed), whose keyframes must not be matched against those of the previous one.
        if detector.keyframes and keyframe['time'] <= detector.keyframes[-1].time:
            rospy.logwarn("UniLGL loop: keyframe stamp went backwards, dropping the %d keyframes of the "
                          "previous run", len(detector.keyframes))
            detector.keyframes.clear()
        results = detector.add_keyframe(stamp_str(stamp), keyframe['time'], keyframe['points'])
        for result in results:
            rospy.logdebug("UniLGL candidate %s -> %s: desc %.3f, inliers %d, fitness %.2f, accepted %d",
                           stamp_str(stamp), result['db_stamp_key'], result['desc_dist'],
                           result['num_inliers'], result.get('fitness', np.nan), result['accepted'])
            if not result['accepted']:
                continue
            T = result['T_db_query']
            quat = R.from_matrix(T[:3, :3]).as_quat()
            loop_msg = PoseWithCovarianceStamped()
            loop_msg.header.stamp = stamp
            loop_msg.header.frame_id = result['db_stamp_key']
            loop_msg.pose.pose.position.x, loop_msg.pose.pose.position.y, loop_msg.pose.pose.position.z = T[:3, 3]
            (loop_msg.pose.pose.orientation.x, loop_msg.pose.pose.orientation.y,
             loop_msg.pose.pose.orientation.z, loop_msg.pose.pose.orientation.w) = quat
            loop_msg.pose.covariance = result['cov'].flatten().tolist()
            pub_loop.publish(loop_msg)
            rospy.loginfo("UniLGL loop %s -> %s: desc %.3f, inliers %d, fitness %.2f",
                          stamp_str(stamp), result['db_stamp_key'], result['desc_dist'],
                          result['num_inliers'], result.get('fitness', np.nan))

    def detection_thread():
        while not rospy.is_shutdown():
            try:
                keyframe = keyframe_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                detect(keyframe)
            except Exception:
                rospy.logerr("UniLGL loop: keyframe %s failed\n%s", stamp_str(keyframe['stamp']), traceback.format_exc())

    threading.Thread(target=detection_thread, daemon=True).start()
    # One message per scan on both topics: the queues only have to absorb a stall of the callbacks.
    rospy.Subscriber('cloud_registered', PointCloud2, cloud_callback, queue_size=1000, buff_size=2**24)
    rospy.Subscriber('Odometry', Odometry, odom_callback, queue_size=1000)
    rospy.loginfo("UniLGL loop detector ready")
    rospy.spin()


if __name__ == '__main__':
    main()
