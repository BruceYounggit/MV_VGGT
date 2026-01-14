class Easydict:
    def __init__(self, dictionary):
        for key, value in dictionary.items():
            if key.startswith("__"):  # 过滤特殊键（如__dict__）
                continue
            if isinstance(value, dict):  # 递归处理嵌套字典
                value = Easydict(value)
            setattr(self, key, value)  # 动态设置属性
