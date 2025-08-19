from utils.clustering import Order
from utils.trajectory import Taxi_trajectory

order = Order(order_by_OD_file="./data/order_by_OD.csv")
order.run_clustering()

taxis = Taxi_trajectory("./data/best_match_order.csv", "./data/unmatched_order.csv")
taxis.run_workflow()
