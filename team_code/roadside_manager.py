import xml.etree.ElementTree as ET
import os

import numpy as np
import carla


def get_relative_transform(ego_matrix, vehicle_matrix):

    relative_pos = vehicle_matrix[:3, 3] - ego_matrix[:3, 3]
    rot = ego_matrix[:3, :3].T
    relative_pos = rot @ relative_pos
    return relative_pos


class RoadsideConfig:

    rs_camera_width = 1024
    rs_camera_height = 512
    rs_camera_fov = 90
    lidar_channels = 64
    lidar_rotation_frequency = 10
    lidar_range = 75


class RoadsideManager:
    def __init__(self, world, ego_vehicle, global_route_world,
                 config=None, sensor_tick=None, routes_xml=None):


        self._world = world
        self._vehicle = ego_vehicle
        self._global_route_world = global_route_world
        self.config = config if config is not None else RoadsideConfig()

        if sensor_tick is None:
            sensor_tick = 1.0 / float(os.environ.get('AGENT_FPS', 10.0))
        self.sensor_tick = sensor_tick
        self.routes_xml = routes_xml if routes_xml is not None else os.environ.get('ROUTES', '')

        self.roadside_sensors = []
        self.roadside_sensor_locations = []
        self.roadside_sensor_data = {}       # "roadside_<idx>_<rgb|depth|lidar>" -> ndarray

    # ------------------------------------------------------------------ #

    # ------------------------------------------------------------------ #
    def setup(self):
        print("=== [RoadsideManager] route-based roadside sensor setup ===")
        self.roadside_sensor_locations = self.get_route_based_sensor_locations()
        if not self.roadside_sensor_locations:
            print("[RoadsideManager] Warning: no roadside sensor locations found along route")
            return

        self.roadside_sensor_data = {}
        bp_lib = self._world.get_blueprint_library()
        sensor_count = 0
        for i, location in enumerate(self.roadside_sensor_locations):
            try:
                sensor_id = f"roadside_{i}"
                transform = carla.Transform(
                    carla.Location(location[0], location[1], location[2]),
                    carla.Rotation(location[3], location[4], location[5]),
                )
                if not self._world.get_map().get_waypoint(transform.location):
                    print(f"[RoadsideManager] loc {transform.location} not on road, skip")
                    continue

                # RGB
                camera_bp = bp_lib.find('sensor.camera.rgb')
                camera_bp.set_attribute('image_size_x', str(self.config.rs_camera_width))
                camera_bp.set_attribute('image_size_y', str(self.config.rs_camera_height))
                camera_bp.set_attribute('fov', str(self.config.rs_camera_fov))
                camera_bp.set_attribute('sensor_tick', str(self.sensor_tick))
                camera = self._world.spawn_actor(camera_bp, transform)
                camera.listen(lambda image, sid=sensor_id: self._on_roadside_camera_data(image, sid))
                self.roadside_sensors.append(camera)

                # Depth
                depth_bp = bp_lib.find('sensor.camera.depth')
                depth_bp.set_attribute('image_size_x', str(self.config.rs_camera_width))
                depth_bp.set_attribute('image_size_y', str(self.config.rs_camera_height))
                depth_bp.set_attribute('fov', str(self.config.rs_camera_fov))
                depth_bp.set_attribute('sensor_tick', str(self.sensor_tick))
                depth_camera = self._world.spawn_actor(depth_bp, transform)
                depth_camera.listen(lambda image, sid=sensor_id: self._on_roadside_depth_camera_data(image, sid))
                self.roadside_sensors.append(depth_camera)


                lidar_bp = bp_lib.find('sensor.lidar.ray_cast')
                lidar_bp.set_attribute('channels', str(self.config.lidar_channels))
                lidar_bp.set_attribute('points_per_second', '300000')
                lidar_bp.set_attribute('rotation_frequency', str(self.config.lidar_rotation_frequency))
                lidar_bp.set_attribute('range', str(self.config.lidar_range))
                lidar_bp.set_attribute('sensor_tick', str(self.sensor_tick))
                lidar_bp.set_attribute('horizontal_fov', '120.0')
                lidar_bp.set_attribute('upper_fov', '15.0')
                lidar_bp.set_attribute('lower_fov', '-45.0')
                lidar = self._world.spawn_actor(lidar_bp, transform)
                lidar.listen(lambda pc, sid=sensor_id: self._on_roadside_lidar_data(pc, sid))
                self.roadside_sensors.append(lidar)

                sensor_count += 1
            except Exception as e:  # noqa
                import traceback
                print(f"[RoadsideManager] error setting up sensor {i}: {e}")
                traceback.print_exc()

        print(f"=== [RoadsideManager] setup done, {sensor_count} roadside points, "
              f"{len(self.roadside_sensors)} actors ===")

    def cleanup(self):
        for idx, sensor in enumerate(self.roadside_sensors):
            try:
                if sensor is not None and sensor.is_alive:
                    sensor.stop()
                    sensor.destroy()
            except Exception:  # noqa
                pass
            self.roadside_sensors[idx] = None
        self.roadside_sensors = []
        self.roadside_sensor_data = {}

    # ------------------------------------------------------------------ #

    # ------------------------------------------------------------------ #
    def get_active_roadside(self):


        selected = self._select_nearest_sensor_data()
        if not selected or 'current_roadside_sensor' not in selected:
            return None
        info = selected['current_roadside_sensor']
        sid = info['id']
        if sid is None:
            return None
        rgb = selected.get(f"{sid}_rgb", None)
        if rgb is None:
            return None
        idx = info['idx']
        cam_actor = None
        cam_index = idx * 3
        if 0 <= cam_index < len(self.roadside_sensors):
            cam_actor = self.roadside_sensors[cam_index]
        if cam_actor is None or not cam_actor.is_alive:
            return None
        cam2world = np.array(cam_actor.get_transform().get_matrix(), dtype=np.float64)
        return dict(
            sensor_id=sid,
            idx=idx,
            distance=float(info.get('distance_to_ego', 0.0)),
            rgb=rgb,
            cam2world=cam2world,
        )

    def _select_nearest_sensor_data(self):

        if not self.roadside_sensor_data:
            return {}
        ego_transform = self._vehicle.get_transform()
        ego_location = ego_transform.location
        ego_matrix = np.array(ego_transform.get_matrix())

        sensor_ids = set()
        for key in self.roadside_sensor_data.keys():
            if key.startswith('roadside_'):
                parts = key.split('_')
                if len(parts) >= 2:
                    sensor_ids.add(f"{parts[0]}_{parts[1]}")

        nearest_sensor_id = None
        min_distance = float('inf')
        nearest_sensor_idx = -1
        nearest_sensor_id_alter = None
        min_distance_alter = float('inf')
        nearest_sensor_idx_alter = -1

        for sensor_id in sensor_ids:
            sensor_idx = int(sensor_id.split('_')[1])
            if sensor_idx >= len(self.roadside_sensor_locations):
                continue
            loc_data = self.roadside_sensor_locations[sensor_idx]
            sensor_location = carla.Location(loc_data[0], loc_data[1], loc_data[2])
            distance = ego_location.distance(sensor_location)

            sensor_matrix = np.array(
                carla.Transform(sensor_location, carla.Rotation()).get_matrix())
            relative_pos = get_relative_transform(ego_matrix, sensor_matrix)

            if distance < min_distance_alter:
                min_distance_alter = distance
                nearest_sensor_id_alter = sensor_id
                nearest_sensor_idx_alter = sensor_idx


            if relative_pos[0] < -20:
                continue
            if distance < min_distance:
                min_distance = distance
                nearest_sensor_id = sensor_id
                nearest_sensor_idx = sensor_idx

        if nearest_sensor_id:
            result = {k: v for k, v in self.roadside_sensor_data.items()
                      if nearest_sensor_id in k}
            result['current_roadside_sensor'] = dict(
                id=nearest_sensor_id, idx=nearest_sensor_idx,
                distance_to_ego=float(min_distance))
            return result
        if nearest_sensor_id_alter:
            result = {k: v for k, v in self.roadside_sensor_data.items()
                      if nearest_sensor_id_alter in k}
            result['current_roadside_sensor'] = dict(
                id=nearest_sensor_id_alter, idx=nearest_sensor_idx_alter,
                distance_to_ego=float(min_distance_alter))
            return result
        return {}

    # ------------------------------------------------------------------ #

    # ------------------------------------------------------------------ #
    def _on_roadside_camera_data(self, image, sensor_id):
        array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
        array = np.reshape(array, (image.height, image.width, 4))
        array = array[:, :, :3]
        self.roadside_sensor_data[f"{sensor_id}_rgb"] = array

    def _on_roadside_depth_camera_data(self, image, sensor_id):
        array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
        array = np.reshape(array, (image.height, image.width, 4))
        array = array[:, :, :3]
        self.roadside_sensor_data[f"{sensor_id}_depth"] = array

    def _on_roadside_lidar_data(self, point_cloud, sensor_id):
        try:
            data = np.frombuffer(point_cloud.raw_data, dtype=np.dtype('f4'))
            points = np.reshape(data, (-1, 4))
            if len(points) == 0:
                self.roadside_sensor_data[f"{sensor_id}_lidar"] = np.array([])
                return
            points_xyz = points[:, :3].copy()
            sensor_index = int(sensor_id.split('_')[1])
            lidar_index_in_all = sensor_index * 3 + 2
            sensor_actor = None
            if 0 <= lidar_index_in_all < len(self.roadside_sensors):
                sensor_actor = self.roadside_sensors[lidar_index_in_all]
            if sensor_actor is not None:
                sensor_transform = sensor_actor.get_transform()
                rotation_matrix = np.array(sensor_transform.get_matrix())[:3, :3]
                translation = np.array([sensor_transform.location.x,
                                        sensor_transform.location.y,
                                        sensor_transform.location.z])
                points_world = (rotation_matrix @ points_xyz.T).T + translation
                self.roadside_sensor_data[f"{sensor_id}_lidar"] = points_world
            else:
                self.roadside_sensor_data[f"{sensor_id}_lidar"] = points_xyz
        except Exception as e:  # noqa
            import traceback
            print(f"[RoadsideManager] error in lidar cb {sensor_id}: {e}")
            traceback.print_exc()
            self.roadside_sensor_data[f"{sensor_id}_lidar"] = np.array([])

    # ------------------------------------------------------------------ #

    # ------------------------------------------------------------------ #
    def get_route_based_sensor_locations(self):
        sensor_locations = []
        try:
            route_waypoints = self.get_route_waypoints()
            if not route_waypoints:
                print("[RoadsideManager] no route waypoints found")
                return sensor_locations

            junctions = self.identify_junctions_along_route(route_waypoints)
            route_segments = self.segment_route_by_junctions(route_waypoints, junctions)
            _n_seg = 0
            for i, segment in enumerate(route_segments):
                _s = self.place_sensors_on_segment(segment, segment_id=i)
                _n_seg += len(_s)
                sensor_locations.extend(_s)

            _inter = self.place_intersection_sensors_along_route(route_waypoints)
            sensor_locations.extend(_inter)
            print(f"[RoadsideManager] breakdown: route_wps={len(route_waypoints)} "
                  f"junctions={len(junctions)} segments={len(route_segments)} "
                  f"segment_sensors={_n_seg} intersection_sensors={len(_inter)}")

            trigger_locations = self.place_trigger_sensors(
                offset_distance=1.0, height=5.0, forward_steps=80)


            filtered = []
            for existing in sensor_locations:
                loc_e = carla.Location(x=existing[0], y=existing[1], z=existing[2])
                too_close = False
                for trig in trigger_locations:
                    loc_t = carla.Location(x=trig[0], y=trig[1], z=trig[2])
                    if loc_e.distance(loc_t) < 30.0:
                        too_close = True
                        break
                if not too_close:
                    filtered.append(existing)
            sensor_locations = filtered
            sensor_locations.extend(trigger_locations)
            print(f"[RoadsideManager] placed {len(trigger_locations)} trigger sensors")
        except Exception as e:  # noqa
            import traceback
            print(f"[RoadsideManager] error generating locations: {e}")
            traceback.print_exc()
        return sensor_locations

    def get_route_waypoints(self):
        route_waypoints = []
        try:
            for item in self._global_route_world:
                transform = item[0] if isinstance(item, (tuple, list)) else item
                wp = self._world.get_map().get_waypoint(
                    transform.location, project_to_road=True,
                    lane_type=carla.LaneType.Driving)
                if wp:
                    route_waypoints.append(wp)
        except Exception as e:  # noqa
            print(f"[RoadsideManager] error getting route waypoints: {e}")
        return route_waypoints

    def parse_trigger_points(self):
        trigger_points = []
        route_file = self.routes_xml
        if not route_file or not os.path.exists(route_file):
            print("[RoadsideManager] no ROUTES xml for trigger points")
            return trigger_points
        try:
            tree = ET.parse(route_file)
            root = tree.getroot()
            for trigger in root.iter('trigger_point'):
                x = float(trigger.get('x', 0.0))
                y = float(trigger.get('y', 0.0))
                z = float(trigger.get('z', 0.0))
                yaw = float(trigger.get('yaw', 0.0))
                trigger_points.append(carla.Transform(
                    carla.Location(x=x, y=y, z=z), carla.Rotation(yaw=yaw)))
        except Exception as e:  # noqa
            print(f"[RoadsideManager] error parsing trigger points: {e}")
        return trigger_points

    def place_trigger_sensors(self, offset_distance=1.0, height=5.0, forward_steps=80,
                              max_trigger_dist=25.0):
        sensor_locations = []


        trigger_points = self.parse_trigger_points()
        route_waypoints = self.get_route_waypoints()
        if not route_waypoints:
            return sensor_locations
        for i, trigger_transform in enumerate(trigger_points):
            try:
                trigger_location = trigger_transform.location
                min_dist = float('inf')
                closest_idx = -1
                for j, wp in enumerate(route_waypoints):
                    dist = wp.transform.location.distance(trigger_location)
                    if dist < min_dist:
                        min_dist = dist
                        closest_idx = j
                if min_dist > max_trigger_dist:

                    continue
                target_idx = closest_idx + forward_steps
                if target_idx >= len(route_waypoints):
                    target_idx = len(route_waypoints) - 1
                target_wp = route_waypoints[target_idx]
                look_ahead_count = 0
                while (target_wp.is_junction and target_idx + 1 < len(route_waypoints)
                       and look_ahead_count < 20):
                    target_idx += 1
                    target_wp = route_waypoints[target_idx]
                    look_ahead_count += 1
                target_transform = target_wp.transform
                right_vector = target_transform.get_right_vector()
                sensor_location = target_transform.location + carla.Location(
                    x=right_vector.x * offset_distance,
                    y=right_vector.y * offset_distance,
                    z=height)
                sensor_yaw = (target_transform.rotation.yaw + 180) % 360
                sensor_locations.append([
                    sensor_location.x, sensor_location.y, sensor_location.z,
                    -10.0, sensor_yaw, 0,  # roll, pitch, yaw
                    f"trigger_event_{i}"])
            except Exception as e:  # noqa
                print(f"[RoadsideManager] failed trigger sensor {i}: {e}")
        return sensor_locations

    def identify_junctions_along_route(self, route_waypoints):
        junctions = []
        processed = set()
        for waypoint in route_waypoints:
            if waypoint.is_junction:
                center = self.get_junction_center(waypoint)
                if center:
                    jid = self.get_intersection_id(center)
                    if jid not in processed:
                        junctions.append(dict(id=jid, center=center, waypoint=waypoint))
                        processed.add(jid)
        return junctions

    def segment_route_by_junctions(self, route_waypoints, junctions):
        segments = []
        current_segment = []
        for waypoint in route_waypoints:
            current_segment.append(waypoint)
            is_near_junction = False
            for junction in junctions:
                if waypoint.transform.location.distance(junction['center']) < 10.0:
                    is_near_junction = True
                    break
            if is_near_junction and len(current_segment) > 20:
                segments.append(current_segment)
                current_segment = [waypoint]
        if current_segment:
            segments.append(current_segment)
        return segments

    def place_sensors_on_segment(self, segment_waypoints, segment_id):
        sensor_locations = []
        sensor_interval = 80
        min_junction_distance = 40
        if len(segment_waypoints) < 5:
            return sensor_locations
        segment_length = 0
        for i in range(1, len(segment_waypoints)):
            segment_length += segment_waypoints[i - 1].transform.location.distance(
                segment_waypoints[i].transform.location)
        if segment_length < 100:
            return sensor_locations
        last_sensor_distance = 0
        accumulated_distance = 0
        for i in range(1, len(segment_waypoints)):
            seg_d = segment_waypoints[i - 1].transform.location.distance(
                segment_waypoints[i].transform.location)
            current_total = accumulated_distance + seg_d
            if current_total >= last_sensor_distance + sensor_interval:
                if segment_length - current_total >= min_junction_distance:
                    loc = self.calculate_roadside_position(
                        segment_waypoints[i], offset_distance=1.0, height=5.0)
                    if loc:
                        loc.append(f"segment_{segment_id}")
                        sensor_locations.append(loc)
                        last_sensor_distance = current_total
            accumulated_distance += seg_d
        return sensor_locations

    def place_intersection_sensors_along_route(self, route_waypoints):
        intersection_locations = []
        processed = set()
        for i, waypoint in enumerate(route_waypoints):
            if waypoint.is_junction:
                center = self.get_junction_center(waypoint)
                if not center:
                    continue
                iid = self.get_intersection_id(center)
                if iid not in processed:
                    approach = self.calculate_approach_direction_at_intersection(
                        route_waypoints, i)
                    loc = self.calculate_junction_sensor_position(
                        center, approach, distance=27.0)
                    if loc:
                        loc.append(f"intersection_{iid}")
                        intersection_locations.append(loc)
                    processed.add(iid)
        return intersection_locations

    def calculate_approach_direction_at_intersection(self, route_waypoints, junction_index):
        for i in range(junction_index - 1, -1, -1):
            if not route_waypoints[i].is_junction:
                return self.get_road_orientation(route_waypoints[i])
        return 0.0

    def get_road_orientation(self, waypoint):
        try:
            if waypoint is None:
                return 0.0
            orientation = waypoint.transform.rotation.yaw
            if orientation < 0:
                orientation += 360
            elif orientation >= 360:
                orientation %= 360
            return orientation
        except Exception:  # noqa
            return 0.0

    def get_junction_center(self, junction_waypoint):
        try:
            jwps = junction_waypoint.get_junction().get_waypoints(carla.LaneType.Driving)
            if not jwps:
                return junction_waypoint.transform.location
            tx = ty = tz = 0.0
            count = 0
            for wp_pair in jwps:
                for wp in (wp_pair[0], wp_pair[1]):
                    loc = wp.transform.location
                    tx += loc.x
                    ty += loc.y
                    tz += loc.z
                    count += 1
            if count > 0:
                return carla.Location(tx / count, ty / count, tz / count)
            return junction_waypoint.transform.location
        except Exception as e:  # noqa
            print(f"[RoadsideManager] error junction center: {e}")
            return junction_waypoint.transform.location

    def get_intersection_id(self, location, precision=30.0):
        x = round(location.x / precision) * precision
        y = round(location.y / precision) * precision
        return f"intersection_{x}_{y}"

    def calculate_roadside_position(self, waypoint, offset_distance=0, height=5.0):
        try:
            transform = waypoint.transform
            right_vector = transform.get_right_vector()
            sensor_location = transform.location + carla.Location(
                right_vector.x * offset_distance,
                right_vector.y * offset_distance,
                height)

            pitch = (transform.rotation.yaw + 180) % 360
            return [sensor_location.x, sensor_location.y, sensor_location.z,
                    -10, pitch, 0]  # roll, pitch, yaw
        except Exception as e:  # noqa
            print(f"[RoadsideManager] failed roadside position: {e}")
            return None

    def calculate_junction_sensor_position(self, center_location, road_direction,
                                            distance=27.0, height=5.0):
        try:
            angle_rad = np.deg2rad(road_direction)
            x_offset = distance * np.cos(angle_rad + np.pi)
            y_offset = distance * np.sin(angle_rad + np.pi)
            sensor_location = carla.Location(
                center_location.x + x_offset,
                center_location.y + y_offset,
                center_location.z + height)
            sensor_yaw = road_direction % 360
            return [sensor_location.x, sensor_location.y, sensor_location.z,
                    -10, sensor_yaw, 0]  # roll, pitch, yaw
        except Exception as e:  # noqa
            print(f"[RoadsideManager] failed junction sensor position: {e}")
            return None
