import logging
import os
import sys


def setup_log(log_dir="", log_level=logging.INFO):
    """
    Set up the basics of logging system. We have two logging handlers:
    :param log_dir:
    :param log_level:
    :return:
    """

    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    # Create a named logger object
    logger = logging.getLogger()
    # Set the logging level
    logger.setLevel(log_level)

    file_handler = logging.FileHandler(
        log_dir + "running.log", mode="w", encoding="utf-8"
    )
    warning_handler = logging.FileHandler(
        log_dir + "warning.log", mode="w", encoding="utf-8"
    )
    console_handler = logging.StreamHandler()

    formatter = logging.Formatter(
        fmt="%(asctime)s %(levelname)s %(module)s - %(funcName)s: %(message)s",
        datefmt="%m/%d/%Y %I:%M:%S %p",
    )

    # 为文件处理器和控制台处理器设置格式器
    file_handler.setFormatter(formatter)
    warning_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    # 为日志记录器对象添加文件处理器和控制台处理器
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    logger.addHandler(warning_handler)

    return logger
