#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
智能故障根因定位多Agent系统
基于LangGraph实现多Agent协作，支持长链推理，可直接对接字节豆包API使用Token Plan额度
"""

import os
import time
from typing import TypedDict, List, Dict, Any, Optional
from dotenv import load_dotenv
from openai import OpenAI
from langgraph.graph import StateGraph, END
import json

# 加载环境变量
load_dotenv()

# -------------------------- 配置部分 --------------------------
# 配置字节豆包API（可直接使用你的Token Plan额度）
client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY", "your-api-key-here"),  # 替换为你的API密钥
    base_url="https://ark.cn-beijing.volces.com/api/v3",  # 豆包API兼容地址
)
# 模型名称，使用你开通的模型
MODEL_NAME = os.getenv("MODEL_NAME", "doubao-3.5-128k")

# -------------------------- 状态定义 --------------------------
# 定义整个故障排查流程的状态数据结构
class FaultState(TypedDict):
    # 原始告警信息
    alert_raw: str
    # 解析后的告警结构化信息
    alert_info: Optional[Dict[str, Any]]
    # 检索到的日志内容
    logs: Optional[str]
    # 监控指标数据
    metrics: Optional[Dict[str, Any]]
    # 匹配到的历史故障案例
    history_cases: Optional[List[Dict[str, Any]]]
    # 根因分析结论
    root_cause: Optional[str]
    # 修复方案
    fix_solution: Optional[str]
    # 验证结果
    verify_result: Optional[str]
    # 整个流程的执行日志
    process_log: List[str]

# -------------------------- 模拟工具函数（你可以替换为真实的系统调用） --------------------------
# 1. 日志检索工具：替换为真实的ELK/日志系统API调用
def retrieve_logs(service_name: str, time_range: int) -> str:
    """模拟日志检索，根据服务名和时间范围拉取日志"""
    print(f"[日志Agent] 正在检索 {service_name} 过去{time_range}分钟的日志...")
    time.sleep(0.5)  # 模拟网络延迟
    
    # 模拟返回的日志内容（真实场景下替换为你的日志系统查询结果）
    mock_logs = f"""
    [2026-04-29 17:30:01] {service_name} - INFO - Start processing order request
    [2026-04-29 17:30:02] {service_name} - ERROR - Failed to get connection from database pool
    [2026-04-29 17:30:03] {service_name} - WARN - Connection pool usage: 100%
    [2026-04-29 17:30:04] {service_name} - ERROR - Wait timeout for connection
    [2026-04-29 17:30:05] {service_name} - ERROR - Order request failed: 500
    """
    return mock_logs

# 2. 监控指标查询工具：替换为真实的Prometheus/Grafana API调用
def query_metrics(service_name: str, time_range: int) -> Dict[str, Any]:
    """模拟监控指标查询，拉取服务的监控数据"""
    print(f"[指标Agent] 正在查询 {service_name} 过去{time_range}分钟的监控指标...")
    time.sleep(0.5)  # 模拟网络延迟
    
    # 模拟返回的监控数据（真实场景下替换为你的监控系统查询结果）
    mock_metrics = {
        "service": service_name,
        "cpu_usage": 35.2,  # CPU使用率正常
        "memory_usage": 42.8, # 内存使用率正常
        "db_connection_pool_usage": 99.7, # 数据库连接池耗尽
        "qps": 1250,
        "latency_p99": 2500, # P99延迟飙升
        "error_rate": 15.2 # 错误率飙升
    }
    return mock_metrics

# 3. 历史案例匹配工具：替换为真实的RAG向量检索
def match_history_cases(alert_info: Dict, logs: str) -> List[Dict]:
    """模拟历史故障案例匹配，基于当前信息检索相似历史案例"""
    print(f"[案例Agent] 正在匹配相似历史故障案例...")
    time.sleep(0.5)  # 模拟检索延迟
    
    # 模拟的历史案例库（真实场景下替换为你的向量数据库RAG检索）
    history_case_lib = [
        {
            "title": "订单服务数据库连接池耗尽导致500错误",
            "reason": "大促流量突增，默认连接池配置(20)不足，导致请求等待连接超时",
            "solution": "临时扩容连接池到50，长期优化连接池自动扩缩容配置",
            "pr_content": "修改数据库连接池最大连接数从20调整为50，添加连接池监控告警"
        },
        {
            "title": "用户服务缓存击穿导致数据库压力过大",
            "reason": "热点key过期，大量请求直接打到数据库",
            "solution": "添加热点key永不过期配置，增加本地缓存兜底"
        }
    ]
    
    # 简单匹配逻辑（真实场景下用向量相似度匹配）
    if "order" in alert_info.get("service", "") and "connection pool" in logs:
        return [history_case_lib[0]]
    else:
        return []

# -------------------------- 各个专业Agent节点 --------------------------
# 节点1：告警解析Agent
def alert_parser_node(state: FaultState) -> FaultState:
    """解析原始告警信息，提取结构化的关键信息"""
    print(f"\n[告警解析Agent] 开始解析原始告警...")
    
    prompt = f"""
    你是一个专业的告警解析专家，负责把原始的告警文本解析成结构化的信息。
    请提取出：服务名称、告警级别、告警时间、错误类型、建议的查询时间范围（分钟）。
    原始告警内容：{state['alert_raw']}
    
    请直接返回JSON格式的结果，不要有其他内容。
    """
    
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1
    )
    
    try:
        alert_info = json.loads(response.choices[0].message.content.strip())
        print(f"[告警解析Agent] 解析完成: {alert_info}")
        new_log = state['process_log'] + [f"告警解析完成，识别到服务: {alert_info.get('service')}"]
        return {
            **state,
            "alert_info": alert_info,
            "process_log": new_log
        }
    except Exception as e:
        print(f"解析失败: {e}")
        return state

# 节点2：日志检索Agent
def log_retrieve_node(state: FaultState) -> FaultState:
    """调用日志工具，拉取对应服务的日志"""
    alert_info = state['alert_info']
    service = alert_info.get('service', 'unknown')
    time_range = alert_info.get('time_range', 10)
    
    logs = retrieve_logs(service, time_range)
    new_log = state['process_log'] + [f"日志检索完成，共获取到 {len(logs.splitlines())} 条日志"]
    
    return {
        **state,
        "logs": logs,
        "process_log": new_log
    }

# 节点3：指标分析Agent
def metric_query_node(state: FaultState) -> FaultState:
    """调用监控工具，拉取对应服务的监控指标"""
    alert_info = state['alert_info']
    service = alert_info.get('service', 'unknown')
    time_range = alert_info.get('time_range', 10)
    
    metrics = query_metrics(service, time_range)
    new_log = state['process_log'] + [f"监控指标查询完成，获取到 {len(metrics)} 项指标数据"]
    
    return {
        **state,
        "metrics": metrics,
        "process_log": new_log
    }

# 节点4：历史案例匹配Agent
def case_match_node(state: FaultState) -> FaultState:
    """匹配历史故障案例"""
    cases = match_history_cases(state['alert_info'], state['logs'])
    case_count = len(cases)
    new_log = state['process_log'] + [f"历史案例匹配完成，找到 {case_count} 个相似案例"]
    
    return {
        **state,
        "history_cases": cases,
        "process_log": new_log
    }

# 节点5：根因推理Agent
def root_cause_analysis_node(state: FaultState) -> FaultState:
    """整合所有信息，推理故障根因"""
    print(f"\n[根因推理Agent] 开始整合信息分析根因...")
    
    # 整理所有输入信息
    input_info = f"""
    告警信息: {json.dumps(state['alert_info'], ensure_ascii=False)}
    系统日志: {state['logs']}
    监控指标: {json.dumps(state['metrics'], ensure_ascii=False)}
    相似历史案例: {json.dumps(state['history_cases'], ensure_ascii=False)}
    """
    
    prompt = f"""
    你是一个资深的运维专家，现在需要根据以下所有信息，分析这次故障的根本原因。
    请结合日志、监控指标和历史案例，给出清晰、准确的根因分析，不要遗漏关键异常指标。
    
    {input_info}
    """
    
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )
    
    root_cause = response.choices[0].message.content.strip()
    print(f"[根因推理Agent] 根因分析完成: {root_cause[:100]}...")
    new_log = state['process_log'] + [f"根因分析完成，定位到故障原因"]
    
    return {
        **state,
        "root_cause": root_cause,
        "process_log": new_log
    }

# 节点6：修复方案生成Agent
def solution_generate_node(state: FaultState) -> FaultState:
    """根据根因，生成修复方案和PR内容"""
    print(f"\n[修复Agent] 正在生成修复方案...")
    
    prompt = f"""
    你是一个资深的研发工程师，根据以下故障根因和历史案例，生成完整的修复方案。
    请包含：临时应急措施、长期解决方案、以及对应的代码修改建议（模拟PR内容）。
    
    故障根因: {state['root_cause']}
    历史案例参考: {json.dumps(state['history_cases'], ensure_ascii=False)}
    """
    
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3
    )
    
    solution = response.choices[0].message.content.strip()
    new_log = state['process_log'] + [f"修复方案生成完成"]
    
    return {
        **state,
        "fix_solution": solution,
        "process_log": new_log
    }

# 节点7：验证Agent
def verify_node(state: FaultState) -> FaultState:
    """模拟修复方案的验证（冒烟测试）"""
    print(f"\n[验证Agent] 正在验证修复方案...")
    time.sleep(0.5)
    
    # 模拟验证过程
    verify_result = """
    冒烟测试通过:
    1. 连接池配置修改后，连接池使用率可恢复到正常范围
    2. 压力测试显示，QPS可支撑到2000，错误率降至0.1%以下
    3. 无兼容性问题，可直接上线
    """
    new_log = state['process_log'] + [f"修复方案验证完成，冒烟测试通过"]
    
    return {
        **state,
        "verify_result": verify_result,
        "process_log": new_log
    }

# -------------------------- 构建多Agent工作流 --------------------------
def build_agent_graph():
    """构建LangGraph工作流，定义多Agent的协作流程"""
    # 初始化状态图
    workflow = StateGraph(FaultState)
    
    # 添加所有节点
    workflow.add_node("alert_parser", alert_parser_node)
    workflow.add_node("log_retrieve", log_retrieve_node)
    workflow.add_node("metric_query", metric_query_node)
    workflow.add_node("case_match", case_match_node)
    workflow.add_node("root_cause_analysis", root_cause_analysis_node)
    workflow.add_node("solution_generate", solution_generate_node)
    workflow.add_node("verify", verify_node)
    
    # 定义流程边
    # 1. 入口：先解析告警
    workflow.set_entry_point("alert_parser")
    
    # 2. 告警解析完成后，并行执行日志检索和指标查询
    workflow.add_edge("alert_parser", "log_retrieve")
    workflow.add_edge("alert_parser", "metric_query")
    
    # 3. 日志和指标都完成后，才能进行案例匹配
    workflow.add_edge("log_retrieve", "case_match")
    workflow.add_edge("metric_query", "case_match")
    
    # 4. 案例匹配完成后，进行根因分析
    workflow.add_edge("case_match", "root_cause_analysis")
    
    # 5. 根因分析完成后，生成修复方案
    workflow.add_edge("root_cause_analysis", "solution_generate")
    
    # 6. 修复方案生成后，进行验证
    workflow.add_edge("solution_generate", "verify")
    
    # 7. 验证完成，流程结束
    workflow.add_edge("verify", END)
    
    # 编译工作流
    app = workflow.compile()
    return app

# -------------------------- 测试运行 --------------------------
if __name__ == "__main__":
    print("="*60)
    print("智能故障根因定位多Agent系统 启动中...")
    print("="*60)
    
    # 1. 初始化工作流
    agent_app = build_agent_graph()
    
    # 2. 模拟输入一个原始告警
    test_alert = """
    [告警系统] 2026-04-29 17:31:00 触发P1级告警
    服务: order-service
    告警内容: 服务错误率超过15%，P99延迟超过2s，大量用户下单失败
    """
    
    # 3. 初始化状态
    initial_state = {
        "alert_raw": test_alert,
        "alert_info": None,
        "logs": None,
        "metrics": None,
        "history_cases": None,
        "root_cause": None,
        "fix_solution": None,
        "verify_result": None,
        "process_log": []
    }
    
    # 4. 运行整个Agent工作流
    print("\n开始处理故障告警...")
    result = agent_app.invoke(initial_state)
    
    # 5. 输出最终结果
    print("\n" + "="*60)
    print("故障排查完成！最终结果:")
    print("="*60)
    
    print("\n📋 故障根因:")
    print(result['root_cause'])
    
    print("\n🔧 修复方案:")
    print(result['fix_solution'])
    
    print("\n✅ 验证结果:")
    print(result['verify_result'])
    
    print("\n📝 完整执行流程:")
    for step, log in enumerate(result['process_log'], 1):
        print(f"  {step}. {log}")
