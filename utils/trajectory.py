import pandas as pd
import numpy as np
import datetime
import random
import uuid
import logging
import time
import functools

from log import setup_log
from mpmath import timing
from tqdm import tqdm
from sklearn.neighbors import BallTree

"""
同一辆出租车的相邻两个订单之间的匹配规则：
1. 订单1结束位置和订单2开始位置之间距离小于5km
2. 订单1结束时间和订单2开始时间之间的时间间隔小于10分钟

Pseudo code:
1. 以matched_order中的匹配订单构建虚拟订单vir_matched_order，选取开始时间早的订单作为开始时间和经纬度，结束晚的订单作为结束时间和经纬度，
行驶状态为 “搭载两个乘客”2，同时保留matched_id中的原始订单号
2. 将unmatched_order中的订单与vir_matched_order中订单concat
3. 对每个订单，创建一个新的列，内容为与该订单匹配的订单编号列表
"""

logger = setup_log("../log")


def timeit(func):
    """Decorator to measure execution time of a function."""

    @functools.wraps(func)  # preserve original function metadata
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()  # high-precision timer
        result = func(*args, **kwargs)
        end_time = time.perf_counter()
        elapsed = end_time - start_time
        print(f"[{func.__name__}] executed in {elapsed:.6f} seconds")
        return result

    return wrapper


class Taxi_trajectory:
    def __init__(self, best_match_order_file="", unmatched_order_file=""):
        self.best_match_order = pd.read_csv(best_match_order_file)
        self.unmatched_order = pd.read_csv(unmatched_order_file)
        self.all_orders = None
        self.visited_order_set = set()
        self.taxi_trajectories = None

    def prepare_data(self):
        for time_col in ["开始时间1", "开始时间2", "结束时间1", "结束时间2"]:
            self.best_match_order[time_col] = pd.to_datetime(
                self.best_match_order[time_col], format="%Y-%m-%d %H:%M:%S"
            )
        for time_col in ["开始时间", "结束时间"]:
            self.unmatched_order[time_col] = pd.to_datetime(
                self.unmatched_order[time_col], format="%Y-%m-%d %H:%M:%S"
            )

        # 1.创建虚拟订单开始结束时间、经纬度
        self.best_match_order["start_order"] = self.best_match_order.apply(
            lambda row: 1 if row["开始时间1"] < row["开始时间2"] else 2, axis=1
        )
        self.best_match_order["end_order"] = self.best_match_order.apply(
            lambda row: 1 if row["结束时间1"] > row["结束时间2"] else 2, axis=1
        )
        self.best_match_order["start_time"] = self.best_match_order.apply(
            lambda row: (
                row["开始时间1"] if row["start_order"] == 1 else row["开始时间2"]
            ),
            axis=1,
        )
        self.best_match_order["end_time"] = self.best_match_order.apply(
            lambda row: row["结束时间1"] if row["end_order"] == 1 else row["结束时间2"],
            axis=1,
        )
        self.best_match_order[["start_lat", "start_lon"]] = self.best_match_order.apply(
            lambda row: (
                (row["开始纬度1"], row["开始经度1"])
                if row["start_order"] == 1
                else (row["开始纬度2"], row["开始经度2"])
            ),
            axis=1,
            result_type="expand",
        )
        self.best_match_order[["end_lat", "end_lon"]] = self.best_match_order.apply(
            lambda row: (
                (row["结束纬度1"], row["结束经度1"])
                if row["end_order"] == 1
                else (row["结束纬度2"], row["结束经度2"])
            ),
            axis=1,
            result_type="expand",
        )

        vir_match_order = self.best_match_order[
            [
                "start_time",
                "start_lon",
                "start_lat",
                "end_time",
                "end_lon",
                "end_lat",
                "match_id",
                "订单编号1",
            ]
        ].copy()
        vir_match_order.rename(columns={"订单编号1": "order_id"}, inplace=True)
        vir_match_order.loc[:, "搭载乘客数"] = 2

        logging.info(
            "Orders with two passengers generated successfully, {} two passengers orders in total".format(
                len(vir_match_order)
            )
        )

        # 2. 将self.unmatched_order中的订单与vir_matched_order中订单concat
        self.unmatched_order = self.unmatched_order.rename(
            columns={
                "订单编号": "order_id",
                "开始时间": "start_time",
                "开始经度": "start_lon",
                "开始纬度": "start_lat",
                "结束时间": "end_time",
                "结束经度": "end_lon",
                "结束纬度": "end_lat",
                "匹配订单": "match_id",
            }
        )
        self.unmatched_order = self.unmatched_order[
            [
                "order_id",
                "start_time",
                "start_lon",
                "start_lat",
                "end_time",
                "end_lon",
                "end_lat",
                "match_id",
            ]
        ]
        self.unmatched_order["搭载乘客数"] = 1

        logging.info(
            "Orders with one passenger generated successfully, {} one passenger orders in total".format(
                len(self.unmatched_order)
            )
        )

        self.all_orders = (
            pd.concat([vir_match_order, self.unmatched_order], ignore_index=True)
            .sort_values(by="start_time")
            .reset_index(drop=True)
        )
        self.all_orders[["previous_order", "next_order"]] = None, None

        logging.info(
            "All orders well prepared, {} orders in total".format(len(self.all_orders))
        )

    def generate_potential_trajectory(self):
        """
        Generate a trajectory for the given order.
        The trajectory is represented as a list of tuples (time, lon, lat).
        """
        # 1. 数据加载与准备
        logging.info("Starting to generate potential trajectories for every order")

        self.all_orders["start_time"] = pd.to_datetime(self.all_orders["start_time"])
        self.all_orders["end_time"] = pd.to_datetime(self.all_orders["end_time"])
        # 将开始结束时间储存为datetime64类型
        sorted_start_idx = np.argsort(self.all_orders["start_time"].values)
        sorted_end_idx = np.argsort(self.all_orders["end_time"].values)
        sorted_start_times = (
            self.all_orders["start_time"]
            .astype("datetime64[ns]")
            .values[sorted_start_idx]
        )
        sorted_end_times = (
            self.all_orders["end_time"].astype("datetime64[ns]").values[sorted_end_idx]
        )

        start_coords_rad = np.radians(
            self.all_orders[["start_lat", "start_lon"]].values
        )
        end_coords_rad = np.radians(self.all_orders[["end_lat", "end_lon"]].values)

        order_values = self.all_orders[
            ["start_time", "end_time", "start_lon", "start_lat", "end_lon", "end_lat"]
        ].values
        n_orders = len(order_values)

        # 2.建立空间索引
        logging.info("Starting Generating taxi order trajectories spatial rules")

        start_tree = BallTree(start_coords_rad, metric="haversine")
        end_tree = BallTree(end_coords_rad, metric="haversine")

        # 3. 定义匹配条件
        logging.info("Starting Generating taxi order trajectories temporal rules")
        TIME_THRESHOLD = datetime.timedelta(minutes=10)
        time_threshold = datetime.timedelta(minutes=2)
        DISTANCE_KM_THRESHOLD = 5.0
        DISTANCE_RAD_THRESHOLD = DISTANCE_KM_THRESHOLD / 6371

        # previous_orders, next_orders分别存储每个订单的前一个和后一个匹配订单
        previous_orders = []
        next_orders = []

        # 4. 筛选轨迹
        for i in range(n_orders):
            # 4.1 时间筛选条件

            # 当前订单的开始时间和结束时间
            cur_start_time = np.datetime64(order_values[i, 0])
            cur_end_time = np.datetime64(order_values[i, 1])

            # # 4.1.1 筛选可以作为上一个订单的候选订单
            # # 上一个订单最早结束时间
            # previous_order_endtime_deadline_begin = np.datetime64(order_values[i,0] - TIME_THRESHOLD)
            # # 上一个订单最晚结束时间
            # previous_order_endtime_deadline_end = np.datetime64(order_values[i,0] - time_threshold)
            # # 上一个订单结束时间的时间窗口
            # earliest_end_time_idx = np.searchsorted(sorted_start_times, previous_order_endtime_deadline_begin, side='left')
            # latest_end_time_idx = np.searchsorted(sorted_end_times, previous_order_endtime_deadline_end, side='right')
            # # 筛选 时间约束上 可以作为上一订单 的候选订单
            # candidate_previous_order_indices = np.arange(earliest_end_time_idx, latest_end_time_idx)
            # candidate_previous_order_indices = candidate_previous_order_indices[candidate_previous_order_indices != i]

            # 4.1.2 筛选可以作为下一个订单的候选订单
            # 下一个订单最早开始时间
            next_order_starttime_deadline_begin = np.datetime64(
                order_values[i, 1] + time_threshold
            )
            # 下一个订单最晚开始时间
            next_order_starttime_deadline_end = np.datetime64(
                order_values[i, 1] + TIME_THRESHOLD
            )
            # 下一个订单开始时间的时间窗口
            earliest_start_time_idx = np.searchsorted(
                sorted_start_times, next_order_starttime_deadline_begin, side="left"
            )
            latest_start_time_idx = np.searchsorted(
                sorted_start_times, next_order_starttime_deadline_end, side="right"
            )
            # 筛选 时间约束上 可以作为下一个订单 的候选订单
            candidate_next_order_indices = sorted_start_idx[
                earliest_start_time_idx:latest_start_time_idx
            ]

            if len(candidate_next_order_indices) == 0:
                next_orders.append([])
                continue

            # 4.2 空间筛选条件
            # 目前订单的开始位置和结束位置
            cur_start_rad = start_coords_rad[i].reshape(1, -1)
            cur_end_rad = end_coords_rad[i].reshape(1, -1)

            # 当前订单结束位置与下一订单开始位置小于DISTANCE_RAD_THRESHOLD
            previous_neighbor_indices = start_tree.query_radius(
                cur_end_rad, r=DISTANCE_RAD_THRESHOLD, return_distance=False
            )[0]
            # 上一订单订单结束位置与当前开始位置小于DISTANCE_RAD_THRESHOLD
            next_neighbor_indices = end_tree.query_radius(
                cur_start_rad, r=DISTANCE_RAD_THRESHOLD, return_distance=False
            )[0]

            # 4.3 满足时间和空间条件，可以作为一辆车前后相邻两个订单的候选订单

            # 三重筛选后的候选订单
            # potential_previous_order = np.intersect1d(
            #     np.intersect1d(candidate_previous_order_indices, next_neighbor_indices, assume_unique=True),
            #     previous_neighbor_indices, assume_unique=True
            # )

            potential_next_order = np.intersect1d(
                np.intersect1d(
                    candidate_next_order_indices,
                    previous_neighbor_indices,
                    assume_unique=True,
                ),
                next_neighbor_indices,
                assume_unique=True,
            )

            # 储存匹配的订单编号
            # previous_orders.append(potential_previous_order)
            next_orders.append(potential_next_order)

            # # 添加边到图中
            # for j in potential_matches:
            #     self.G.add_edge(i, j)

        # order['previous_orders'] = previous_orders
        self.all_orders["potential_next_orders"] = next_orders

        logging.info("Potential trajectory next orders generated successfully")

    def generate_single_trajactory(self, taxi, idx):
        """
        Generate a single trajectory for the given order index.
        """
        # 如果已经遍历所有的订单，返回空
        if len(self.visited_order_set) == len(self.all_orders):
            return None
        # 如果当前订单在visited_order_set中，说明它已经被遍历
        if idx in self.visited_order_set:
            return None

        # 如果当前订单没有potential_next_orders，有两种情况：
        if len(self.all_orders.at[idx, "potential_next_orders"]) == 0:
            # 1. 这是一个孤立的订单，没有之前和后续订单
            # 直接返回当前订单的轨迹
            if self.all_orders.at[idx, "previous_order"] is None:
                taxi = self.all_orders.iloc[[idx]].copy()
                taxi["taxi_id"] = str(uuid.uuid1())
                taxi["轨迹序号"] = np.arange(1, len(taxi) + 1)
                return taxi
            # 2. 这是一个终点订单，聚合返回当前订单的轨迹
            else:
                self.visited_order_set.add(idx)
                taxi.append(self.all_orders.iloc[idx])
                taxi = pd.concat(taxi, axis=1).T
                taxi["taxi_id"] = str(uuid.uuid1())
                taxi = self.fill_trajactory_with_empty_driving(taxi)
                return taxi
        else:
            self.visited_order_set.add(idx)
            # 如果没有potential_next_orders, 说明这是最后一个订单
            potential_next = (
                set(self.all_orders.at[idx, "potential_next_orders"])
                - self.visited_order_set
            )
            if not potential_next:
                taxi.append(self.all_orders.iloc[idx])
                taxi = pd.concat(taxi, axis=1).T
                taxi["taxi_id"] = str(uuid.uuid1())
                return self.fill_trajactory_with_empty_driving(taxi)

            # 如果当前订单有potential_next_orders，随机选择一个作为下一个订单
            next_order = random.choice(list(potential_next))
            self.all_orders.loc[idx, "next_order"] = next_order
            self.all_orders.loc[next_order, "previous_order"] = idx

            taxi.append(self.all_orders.iloc[idx])

            return self.generate_single_trajactory(taxi, next_order)

    def fill_trajactory_with_empty_driving(self, taxi):
        """
        Generate an empty driving trajectory.
        """
        if taxi is None or len(taxi) <= 1:
            taxi["轨迹序号"] = 1
            return taxi

        trajectory_rows = []
        taxi_id = taxi.iloc[0]["taxi_id"]

        for i in range(len(taxi) - 1):
            # 1. Add the original passenger trip
            trajectory_rows.append(taxi.iloc[i].to_dict())

            # 2. Create and add the empty driving trip that follows
            empty_trip = {
                "start_time": taxi.iloc[i]["end_time"],
                "start_lon": taxi.iloc[i]["end_lon"],
                "start_lat": taxi.iloc[i]["end_lat"],
                "end_time": taxi.iloc[i + 1]["start_time"],
                "end_lon": taxi.iloc[i + 1]["start_lon"],
                "end_lat": taxi.iloc[i + 1]["start_lat"],
                "搭载乘客数": 0,
                "taxi_id": taxi_id,
                "轨迹序号": None,
            }
            trajectory_rows.append(empty_trip)

        # 3. Add the very last passenger trip
        trajectory_rows.append(taxi.iloc[-1].to_dict())

        # 4. Create the final DataFrame from the list of rows
        taxi_traj = pd.DataFrame(trajectory_rows)

        # Ensure the column order matches the input DataFrame
        taxi_traj["轨迹序号"] = np.arange(1, len(taxi_traj) + 1)
        return taxi_traj

    @timeit
    def generate_trajactories_for_all_orders(self):
        """
        Generate trajectories for all orders.
        """
        self.prepare_data()
        self.generate_potential_trajectory()
        taxis = []

        logging.info("Assigning trajectories to taxis")
        # 遍历所有订单，生成轨迹
        for idx in tqdm(range(len(self.all_orders)), desc="Generating Trajectories"):
            # 如果已经遍历所有的订单，跳出循环
            if len(self.visited_order_set) == len(self.all_orders):
                break
            if idx in self.visited_order_set:
                continue
            else:
                taxi = self.generate_single_trajactory([], idx)
                taxis.append(taxi)
        taxis = [t for t in taxis if t is not None]
        self.taxi_trajectories = pd.concat(taxis)

    def post_process_trajectories(self):
        """
        Post-process the generated trajectories to remove unnecessary columns and format the DataFrame.
        :return:
        """
        logging.info("Post-processing Trajectories")
        self.taxi_trajectories.drop(
            columns=[
                "match_id",
                "order_id",
                "previous_order",
                "next_order",
                "potential_next_orders",
            ],
            inplace=True,
        )
        self.taxi_trajectories.reset_index(inplace=True)
        self.taxi_trajectories = self.taxi_trajectories[
            [
                "taxi_id",
                "轨迹序号",
                "start_time",
                "end_time",
                "start_lon",
                "start_lat",
                "end_lon",
                "end_lat",
                "搭载乘客数",
            ]
        ]
        self.taxi_trajectories.columns = [
            "车辆编号",
            "轨迹序号",
            "开始时间",
            "结束时间",
            "开始经度",
            "开始纬度",
            "结束经度",
            "结束纬度",
            "搭载乘客数",
        ]

    def run_workflow(self):
        """
        Run the entire workflow to generate taxi trajectories.
        """
        self.generate_trajactories_for_all_orders()
        self.post_process_trajectories()

        logging.info("Saving taxi trajectories to CSV and Excel files")
        # taxi.taxi_trajectories.to_csv("./taxi_trajectories.csv", index=False)
        # taxi.taxi_trajectories.to_excel("./excel/taxi_trajectories.xlsx", index=False)

        logging.info("Run workflow completed successfully")


# todo: 加入timeit decorator
