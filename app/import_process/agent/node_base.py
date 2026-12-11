from abc import ABC, abstractmethod
from time import sleep

from app.core.logger import logger
from app.import_process.agent.state import ImportState
from app.utils.format_utils import format_state
from app.utils.task_utils import (
    add_running_task,
    add_done_task,
    is_task_cancelled,
    TaskCancelledError,
)


class NodeBase(ABC):
    """
    导入流程节点基类
    所有节点类都应继承此基类，实现 process 方法
    使用示例:
        class NodeXx(BaseNode):
            name = "node_xx"
            def process(self, state):
                # 实现具体逻辑
                return state

        # 作为 LangGraph 节点使用
        node_xx = NodeXx()
        workflow.add_node("node_xx", node_xx)
    """

    # 节点名称，子类应覆盖
    name: str = "node_base"

    def __init__(self):
        """
        强制子类设置 name
        """

        if self.name == "node_base":
            raise ValueError(f"子类 {self.__class__.__name__} 必须覆盖 name 类属性")

    def __call__(self, state: ImportState) -> ImportState:
        """
        节点执行入口
        LangGraph 调用节点时会调用此方法，提供统一的日志输出、任务追踪和异常处理，类似于切面
        :param state: 工作流状态对象
        :return: 更新后的状态对象
        """

        # 节点启动日志，打印当前工作流状态
        logger.info(f"{'*' * 20}【{self.name}】节点启动{'*' * 20}")
        logger.debug(f"【{self.name}】节点当前工作流状态：{format_state(state)}")

        task_id = state["task_id"]
        # 用户已点击停止：不再启动新节点
        if is_task_cancelled(task_id):
            raise TaskCancelledError(f"任务 {task_id} 已被用户手动停止")

        # 任务追踪开始：记录节点运行状态
        add_running_task(task_id, self.name)
        try:
            # 用于main_graph_test流式输出测试
            # sleep(1)

            # 节点核心处理逻辑
            state = self.process(state)
            # 节点执行期间用户可能点击了停止
            if is_task_cancelled(task_id):
                raise TaskCancelledError(f"任务 {task_id} 已被用户手动停止")
        except TaskCancelledError:
            logger.info(f"【{self.name}】任务 {task_id} 已停止，节点退出")
            raise
        except Exception:
            # 统一处理所有步骤的异常
            logger.exception(f"【{self.name}】节点执行失败")
            # 重新抛出异常，确保工作流引擎知道此节点失败并停止后续流程
            raise
        # 任务追踪结束：记录节点运行状态
        add_done_task(task_id, self.name)

        # 节点完成日志，打印当前工作流状态
        logger.debug(f"【{self.name}】节点更新后工作流状态：{format_state(state)}")
        logger.info(f"{'*' * 20}【{self.name}】节点执行完成{'*' * 20}\n")

        return state

    @abstractmethod
    def process(self, state: ImportState) -> ImportState:
        """
        节点核心处理逻辑
        子类必须实现此方法
        :param state: 工作流状态对象
        :return: 更新后的状态对象
        """
        pass
