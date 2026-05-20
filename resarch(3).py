import os
import json
import re
from typing import Dict, List, Any, TypedDict, Annotated
from dotenv import load_dotenv
from openai import OpenAI
from langgraph.graph import StateGraph, END
import operator

# ==================== 环境配置 ====================
load_dotenv()

# 初始化OpenAI客户端（兼容通义千问）
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1")
)

# 默认模型配置
DEFAULT_MODEL = "qwen-max"
DEFAULT_TEMPERATURE = 0.7
DEFAULT_MAX_TOKENS = 4096


# ==================== 工具定义 ====================
class BaseTool:
    name: str
    description: str

    def run(self, **kwargs) -> Any:
        raise NotImplementedError


class PythonREPLTool(BaseTool):
    name = "python_repl"
    description = "执行Python代码并返回结果。输入应该是有效的Python代码。"

    def run(self, code: str) -> str:
        import sys
        import io
        import traceback
        from contextlib import redirect_stdout, redirect_stderr

        stdout = io.StringIO()
        stderr = io.StringIO()

        try:
            with redirect_stdout(stdout), redirect_stderr(stderr):
                namespace = {}
                exec(code, namespace)
            output = stdout.getvalue()
            error = stderr.getvalue()
            return f"输出:\n{output}\n错误:\n{error}" if error else f"输出:\n{output}"
        except Exception:
            return f"执行错误:\n{traceback.format_exc()}"


class SearchTool(BaseTool):
    name = "search"
    description = "搜索网络获取最新信息。输入应该是搜索查询字符串。"

    def run(self, query: str) -> str:
        return f"[模拟搜索结果] 关于'{query}'的信息：这是一个模拟的搜索结果。在实际使用中，请配置Tavily搜索API以获取真实信息。"


# ==================== 状态定义 ====================
class ResearchState(TypedDict):
    topic: str
    plan: Dict[str, Any]
    current_step: int
    research_results: Annotated[List[Dict[str, Any]], operator.add]
    code: str
    code_output: str
    report: str
    messages: Annotated[List[Dict[str, Any]], operator.add]
    errors: List[str]


# ==================== LLM工具函数 ====================
def call_llm(prompt: str, model: str = DEFAULT_MODEL) -> str:
    """调用LLM并返回响应"""
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=DEFAULT_TEMPERATURE,
            max_tokens=DEFAULT_MAX_TOKENS
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"LLM调用错误: {str(e)}"


def extract_json(text: str) -> Dict[str, Any]:
    """从文本中提取JSON"""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        json_match = re.search(r'```json\s*(.*?)\s*```', text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass

        brace_match = re.search(r'\{.*\}', text, re.DOTALL)
        if brace_match:
            try:
                return json.loads(brace_match.group(0))
            except json.JSONDecodeError:
                pass

        return {"error": "无法解析JSON", "raw_text": text}


# ==================== 代理节点定义 ====================
def planner_node(state: ResearchState) -> ResearchState:
    """计划制定节点"""
    print("\n📋 Planner正在制定研究计划...")

    prompt = f"""
    你是一个专业的研究计划制定者。请根据以下研究主题，制定一个详细的研究计划。

    研究主题: {state['topic']}

    请输出严格的JSON格式，不要包含任何其他解释：
    {{
        "title": "研究标题",
        "objective": "研究目标（100字左右）",
        "key_questions": ["关键问题1", "关键问题2", "关键问题3"],
        "steps": [
            {{
                "step_number": 1,
                "description": "步骤描述",
                "agent": "researcher",
                "expected_output": "预期输出"
            }},
            {{
                "step_number": 2,
                "description": "步骤描述", 
                "agent": "researcher",
                "expected_output": "预期输出"
            }},
            {{
                "step_number": 3,
                "description": "步骤描述",
                "agent": "coder",
                "expected_output": "预期输出"
            }}
        ]
    }}
    """

    response = call_llm(prompt)
    plan = extract_json(response)

    return {
        **state,
        "plan": plan,
        "current_step": 0,
        "messages": [{"role": "assistant", "content": f"已制定研究计划: {plan.get('title', '未命名')}"}]
    }


def researcher_node(state: ResearchState) -> ResearchState:
    """研究执行节点"""
    print("\n Researcher正在收集信息...")

    current_step = state["current_step"]
    steps = state["plan"].get("steps", [])

    if current_step >= len(steps):
        return {**state, "current_step": current_step + 1}

    step = steps[current_step]

    prompt = f"""
    你是一个专业的研究人员。请根据以下研究步骤，收集相关信息并进行分析总结。

    研究主题: {state['topic']}
    当前步骤: {step['step_number']} - {step['description']}
    预期输出: {step['expected_output']}

    请输出严格的JSON格式，不要包含任何其他解释：
    {{
        "step_number": {step['step_number']},
        "topic": "{step['description']}",
        "summary": "详细的研究摘要（300字左右）",
        "key_findings": ["发现1", "发现2", "发现3"],
        "unanswered_questions": ["未解决的问题1", "未解决的问题2"]
    }}
    """

    response = call_llm(prompt)
    research_result = extract_json(response)

    return {
        **state,
        "research_results": [research_result],
        "current_step": current_step + 1,
        "messages": [{"role": "assistant", "content": f"完成研究步骤: {step['description']}"}]
    }


def coder_node(state: ResearchState) -> ResearchState:
    """代码生成节点"""
    print("\n Coder正在生成代码...")

    current_step = state["current_step"]
    steps = state["plan"].get("steps", [])

    if current_step >= len(steps):
        return {**state, "current_step": current_step + 1}

    step = steps[current_step]
    research_results = state["research_results"]

    prompt = f"""
    你是一个专业的Python开发工程师。请根据以下需求和研究结果，编写高质量、可运行的Python代码。

    研究主题: {state['topic']}
    当前步骤: {step['step_number']} - {step['description']}
    预期输出: {step['expected_output']}

    已有的研究结果:
    {json.dumps(research_results, indent=2, ensure_ascii=False)}

    代码要求：
    1. 代码必须可直接运行
    2. 包含必要的注释
    3. 输出清晰的结果
    4. 处理可能的异常

    请只输出代码，不要包含任何其他解释。
    """

    code = call_llm(prompt)

    print("🔧 正在执行代码...")
    python_repl = PythonREPLTool()
    code_output = python_repl.run(code)

    return {
        **state,
        "code": code,
        "code_output": code_output,
        "current_step": current_step + 1,
        "messages": [{"role": "assistant", "content": f"完成代码生成和执行"}]
    }


def reporter_node(state: ResearchState) -> ResearchState:
    """报告生成节点"""
    print("\n📝 Reporter正在生成最终报告...")

    # 完全修复：使用字符串拼接，避免任何三引号嵌套
    prompt_parts = [
        "你是一个专业的技术报告撰写者。请根据以下所有研究结果，生成一份高质量、结构化的研究报告。\n\n",
        f"研究主题: {state['topic']}\n",
        f"研究计划: {json.dumps(state['plan'], indent=2, ensure_ascii=False)}\n",
        f"研究结果: {json.dumps(state['research_results'], indent=2, ensure_ascii=False)}\n\n",
        "生成的代码:\n",
        "```python\n",
        f"{state.get('code', '无代码')}\n",
        "```\n\n",
        "代码执行结果:\n",
        f"{state.get('code_output', '无输出')}\n\n",
        "请按照以下结构生成Markdown格式的报告：\n",
        f"# 研究报告：{state['topic']}\n\n",
        "## 1. 摘要\n",
        "简要概述研究目的、方法、结果和结论（200字左右）\n\n",
        "## 2. 研究目标\n",
        "详细说明研究的目标和意义\n\n",
        "## 3. 研究方法\n",
        "描述使用的研究方法和工具\n\n",
        "## 4. 研究结果\n",
        "分点详细描述主要研究发现\n\n",
        "## 5. 代码实现\n",
        "展示关键代码和执行结果\n\n",
        "## 6. 结论与展望\n",
        "总结研究成果，提出未来研究方向"
    ]

    prompt = "".join(prompt_parts)
    report = call_llm(prompt)

    return {
        **state,
        "report": report,
        "messages": [{"role": "assistant", "content": "已生成最终研究报告"}]
    }


def router_node(state: ResearchState) -> str:
    """路由节点，决定下一步执行哪个节点"""
    current_step = state["current_step"]
    steps = state["plan"].get("steps", [])

    if current_step >= len(steps):
        return "reporter"

    step = steps[current_step]
    agent = step.get("agent", "researcher").lower()

    if agent == "coder":
        return "coder"
    else:
        return "researcher"


# ==================== 工作流构建 ====================
def build_research_graph():
    """构建研究工作流图"""
    workflow = StateGraph(ResearchState)

    # 添加节点
    workflow.add_node("planner", planner_node)
    workflow.add_node("researcher", researcher_node)
    workflow.add_node("coder", coder_node)
    workflow.add_node("reporter", reporter_node)

    # 设置入口点
    workflow.set_entry_point("planner")

    # 添加边
    workflow.add_conditional_edges(
        "planner",
        router_node,
        {
            "researcher": "researcher",
            "coder": "coder"
        }
    )

    workflow.add_conditional_edges(
        "researcher",
        router_node,
        {
            "researcher": "researcher",
            "coder": "coder",
            "reporter": "reporter"
        }
    )

    workflow.add_conditional_edges(
        "coder",
        router_node,
        {
            "researcher": "researcher",
            "coder": "coder",
            "reporter": "reporter"
        }
    )

    workflow.add_edge("reporter", END)

    return workflow.compile()


# ==================== 主程序 ====================
def main():
    print("=" * 60)
    print("  Researcher AI研究代理系统")
    print("=" * 60)

    # 获取研究主题
    topic = input("\n请输入您的研究主题: ").strip()
    if not topic:
        print("错误：研究主题不能为空")
        return

    # 初始化状态
    initial_state = {
        "topic": topic,
        "plan": {},
        "current_step": 0,
        "research_results": [],
        "code": "",
        "code_output": "",
        "report": "",
        "messages": [],
        "errors": []
    }

    # 构建并运行工作流
    graph = build_research_graph()

    print(f"\n开始研究: {topic}")
    print("-" * 60)

    try:
        final_state = graph.invoke(initial_state)

        # 输出结果
        print("\n" + "=" * 60)
        print(" 研究完成！")
        print("=" * 60)

        # 保存报告
        report_filename = f"research_report_{topic.replace(' ', '_')[:20]}.md"
        with open(report_filename, "w", encoding="utf-8") as f:
            f.write(final_state["report"])

        print(f"\n 研究报告已保存到: {report_filename}")
        print("\n报告预览:")
        print("-" * 60)
        print(final_state["report"][:500] + "..." if len(final_state["report"]) > 500 else final_state["report"])

    except Exception as e:
        print(f"\n 研究过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()