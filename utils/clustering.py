import pandas as pd
import numpy as np
from geopy.distance import geodesic
from sklearn.neighbors import BallTree
import networkx as nx
from tqdm import tqdm
import logging

"""
算法逻辑
1.用Balltree建立空间索引，实现时间复杂度为O(log n)，空间复杂度为O(n)的空间索引
2.使用时间窗口和空间距离筛选订单
3.构建订单匹配图，使用图的节点表示订单，边表示订单之间的匹配关系
4.使用min_weight_matching算法找到最小权重匹配
5.生成匹配、不符条件、最优匹配、不匹配订单
"""
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


class Order:
    def __init__(self, order_by_OD_file=""):
        self.order_by_OD = pd.read_csv(order_by_OD_file)
        self.matched_order = None
        self.unqualified_order = None
        self.unmatched_order = None
        # 订单编号匹配无向图
        self.G = nx.Graph()
        self.best_match_pair = None
        self.best_match_order = None

    def run_clustering(self):
        self.match_order()
        self.generate_matched_order()
        self.generate_unqualified_order()
        self.calculate_matching_metrics()
        self.construct_order_graph()
        self.order_graph_min_weight_matching()
        self.generate_best_match_order()
        self.generate_unmatched_order()

    def match_order(self):
        """
        匹配self.order_by_OD中的订单，匹配条件为：
        1. 订单开始时间在前后10分钟内
        2. 起点和终点的地理距离小于1公里
        运行该函数后，self.order_by_OD将包含一个新列'匹配订单'，数据类型为list，代表每个订单的匹配订单编号list。
        """
        # 1. 数据加载与准备
        logging.info("Loading and preparing data...")
        self.order_by_OD["开始时间"] = pd.to_datetime(self.order_by_OD["开始时间"])
        self.order_by_OD["结束时间"] = pd.to_datetime(self.order_by_OD["结束时间"])
        # 将开始时间转换为datetime64类型
        sorted_idx = np.argsort(self.order_by_OD["开始时间"].values)
        sorted_start_times = (
            self.order_by_OD["开始时间"].astype("datetime64[ns]").values[sorted_idx]
        )
        # 将订单数据转换为numpy数组,便于后续搜索
        orders = self.order_by_OD[
            ["开始时间", "结束时间", "开始纬度", "开始经度", "结束纬度", "结束经度"]
        ].values
        n_orders = len(orders)

        # 2. 建立空间索引
        logging.info("Building spatial indexes...")
        start_coords_rad = np.radians(self.order_by_OD[["开始纬度", "开始经度"]].values)
        end_coords_rad = np.radians(self.order_by_OD[["结束纬度", "结束经度"]].values)

        start_tree = BallTree(start_coords_rad, metric="haversine")
        end_tree = BallTree(end_coords_rad, metric="haversine")

        # 3. 定义匹配条件
        TIME_THRESHOLD = pd.Timedelta(minutes=10)
        DISTANCE_KM_THRESHOLD = 1.0
        DISTANCE_RAD_THRESHOLD = DISTANCE_KM_THRESHOLD / 6371

        # matched_orders 记录与当前order匹配的orders
        matched_orders = []

        # 4. 匹配订单
        for i in tqdm(range(n_orders)):
            time_i = orders[i, 0]

            # 时间窗口筛选
            start_time_window = np.datetime64(time_i - TIME_THRESHOLD)
            end_time_window = np.datetime64(time_i + TIME_THRESHOLD)
            strat_time_idx = np.searchsorted(
                sorted_start_times, start_time_window, side="left"
            )
            end_time_idx = np.searchsorted(
                sorted_start_times, end_time_window, side="right"
            )
            candidate_sorted_indices = sorted_idx[strat_time_idx:end_time_idx]
            time_candidate_indices = candidate_sorted_indices[
                candidate_sorted_indices != i
            ]

            if len(time_candidate_indices) == 0:
                matched_orders.append([])
                continue

            # 起点距离筛选
            start_point_rad = start_coords_rad[i].reshape(1, -1)
            start_neighbor_indices = start_tree.query_radius(
                start_point_rad, r=DISTANCE_RAD_THRESHOLD, return_distance=False
            )[0]
            # 终点距离筛选
            end_point_rad = end_coords_rad[i].reshape(1, -1)
            end_neighbor_indices = end_tree.query_radius(
                end_point_rad, r=DISTANCE_RAD_THRESHOLD, return_distance=False
            )[0]
            # 三重筛选后的候选订单
            potential_matches = np.intersect1d(
                np.intersect1d(
                    time_candidate_indices, start_neighbor_indices, assume_unique=True
                ),
                end_neighbor_indices,
                assume_unique=True,
            )

            # 储存匹配的订单编号
            matched_orders.append(potential_matches)

            # # 添加边到图中
            # for j in potential_matches:
            #     self.G.add_edge(i, j)

        self.order_by_OD["匹配订单"] = matched_orders

    def generate_matched_order(self):
        """
        生成匹配订单的DataFrame，包含所有匹配的订单对。
        """
        logging.info("Generating matched orders...")
        order_array = self.order_by_OD[
            [
                "订单编号",
                "终端ID",
                "开始时间",
                "结束时间",
                "开始纬度",
                "开始经度",
                "结束纬度",
                "结束经度",
            ]
        ].to_numpy()
        # rows 用于储存每行的匹配订单
        rows = []
        # match_set = set()
        for i, matches in enumerate(self.order_by_OD["匹配订单"]):
            if len(matches) == 0:
                continue
            for j in matches:
                #     if (i, j) in match_set or (j, i) in match_set:
                #         continue
                #     match_set.add((i, j))
                order1 = order_array[i]
                order2 = order_array[j]
                rows.append(np.concatenate((order1, order2)))
        self.matched_order = pd.DataFrame(
            rows,
            columns=[
                "订单编号1",
                "终端ID1",
                "开始时间1",
                "结束时间1",
                "开始纬度1",
                "开始经度1",
                "结束纬度1",
                "结束经度1",
                "订单编号2",
                "终端ID2",
                "开始时间2",
                "结束时间2",
                "开始纬度2",
                "开始经度2",
                "结束纬度2",
                "结束经度2",
            ],
        )

    def generate_unqualified_order(self):
        """
        生成未匹配订单的DataFrame，包含所有未匹配的订单。
        """
        logging.info("Generating unqualified orders...")
        matched_order_id = set(self.matched_order["订单编号1"]).union(
            set(self.matched_order["订单编号2"])
        )
        unqualified_order_id = list(
            set(self.order_by_OD["订单编号"]) - matched_order_id
        )
        self.unqualified_order = self.order_by_OD.loc[unqualified_order_id]
        self.unqualified_order.drop(columns=["匹配订单"], inplace=True)

    def calculate_matching_metrics(self):
        """
        添加指标：
        1. 添加列self.matched_order['起终点距离之和'] = 匹配订单的 起点距离+终点距离
        2. 添加列self.matched_order['评价指标'] = self.matched_order['起终点距离之和(m)'] / 2000
        """

        # 计算起点和终点的距离之和
        logging.info("Calculating matching metrics...")
        order1_start_coords = list(
            zip(self.matched_order["开始纬度1"], self.matched_order["开始经度1"])
        )
        order1_end_coords = list(
            zip(self.matched_order["结束纬度1"], self.matched_order["结束经度1"])
        )
        order2_start_coords = list(
            zip(self.matched_order["开始纬度2"], self.matched_order["开始经度2"])
        )
        order2_end_coords = list(
            zip(self.matched_order["结束纬度2"], self.matched_order["结束经度2"])
        )

        disntances = []
        for i in range(len(self.matched_order)):
            start_distance = geodesic(order1_start_coords[i], order2_start_coords[i]).m
            end_distance = geodesic(order1_end_coords[i], order2_end_coords[i]).m
            disntances.append(start_distance + end_distance)

        self.matched_order["起终点距离之和(m)"] = disntances
        self.matched_order["评价指标"] = self.matched_order["起终点距离之和(m)"] / 2000

    def construct_order_graph(self):
        """
        构建订单匹配无向图self.G，其中node为订单编号，edge表示两个node(订单)之间存在匹配关系
        edge的weight为
        """
        logging.info("Constructing order graph...")
        self.G.add_nodes_from(range(len(self.order_by_OD)))
        weighted_edges = zip(
            self.matched_order["订单编号1"],
            self.matched_order["订单编号2"],
            self.matched_order["评价指标"],
        )
        self.G.add_weighted_edges_from(weighted_edges)

    def order_graph_min_weight_matching(self):
        """
        两两匹配匹配self.G中的node（订单）
        maxcardinality=True, 尽可能多地匹配的边数
        """
        logging.info("Finding minimum weight matching in the order graph...")
        self.best_match_pair = nx.min_weight_matching(self.G, weight="weight")

    def generate_best_match_order(self):
        """
        生成两两最佳订单匹配的DataFrame
        """
        best_match_pair = list(self.best_match_pair)
        self.best_match_order = self.matched_order.copy()
        self.best_match_order["match_id"] = list(
            zip(self.best_match_order["订单编号1"], self.best_match_order["订单编号2"])
        )
        self.best_match_order = self.best_match_order[
            self.best_match_order["match_id"].isin(best_match_pair)
        ]

    def generate_unmatched_order(self):
        """
        生成非最优匹配的未匹配订单DataFrame
        """
        best_match_pair = list(self.best_match_pair)
        best_match_id = set([item for tup in best_match_pair for item in tup])
        unmatched_order_id = set(self.order_by_OD["订单编号"]) - best_match_id
        self.unmatched_order = self.order_by_OD[
            self.order_by_OD["订单编号"].isin(unmatched_order_id)
        ]

    def save_order_after_match(self):
        """
        save both matched and unmatched orders to csv and xlsx files
        """
        self.matched_order.to_csv("matched_order.csv", index=False)
        self.matched_order.to_excel("excel/matched_order.xlsx", index=False)

        self.unqualified_order.to_csv("unqualified_order.csv", index=False)
        self.unqualified_order.to_excel("excel/unqualified_order.xlsx", index=False)

        self.best_match_order.to_csv("best_match_order.csv", index=False)
        self.best_match_order.to_excel("excel/best_matched_order.xlsx", index=False)

        self.unmatched_order.to_csv("unmatched_order.csv", index=False)
        self.unmatched_order.to_excel("excel/unmatched_order.xlsx", index=False)


# order.save_order_after_match()

# # 5. 使用Bron-Kerbosch算法查找极大团
# print("Finding maximal cliques (complete subgraphs)...")
# # 查找所有大小>=2的极大团
# cliques = list(nx.find_cliques(G))
# cliques = [c for c in cliques if len(c) >= 2]

# # 6. 分配聚类标签
# print("Assigning cluster labels...")
# # 初始化所有标签为-1（噪声点）
# labels = np.full(n_orders, -1)
#
# for cluster_id, clique in enumerate(cliques):
#     for node in clique:
#         # 如果一个订单属于多个团，分配给最大的团
#         if labels[node] == -1 or len(cliques[labels[node]]) < len(clique):
#             labels[node] = cluster_id

# 7. 更新数据框并分析结果
# df['cluster'] = labels
# print("\nClustering complete.")
# num_clusters = len(cliques)
# print(f"Number of clusters found: {num_clusters}")
# print(f"Number of unclustered (noise) orders: {np.sum(labels == -1)}")
# df.rename(columns={'cluster':'订单匹配'}, inplace=True)
# df.to_csv('../data/order_with_clusters.csv', index=False)
