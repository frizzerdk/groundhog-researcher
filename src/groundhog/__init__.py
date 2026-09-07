__version__ = "0.3.0"

# Base types and interfaces
from groundhog.base import (
    Task, Data, Context, Evaluator,
    EvalStage, StageResult, EvaluationResult,
    Attempt, Workspace, AttemptHistory,
    Strategy, StrategyConfig, param, Optimizer,
    Plan, Search,
    PromptPart, TextPart, ImagePart, AudioPart, Prompt,
    LLMBackend, LLMResponse, BackendRegistry,
    Learnings, Acceptance, Toolkit,
    ToolResult, AgentTool, agent_tool,
    AgentSpec, AgentResult,
    AgentBackend, AgentRegistry,
)

# Utilities
from groundhog.utils.codegen import extract_code, Diff, build_prompt
from groundhog.utils.subprocess_runner import run_code
from groundhog.tools.cost_estimate import estimate_cost, estimate_total_cost

# Default implementations
from groundhog.assemble import assemble_toolkit
from groundhog.utils.selection import SelectionPolicy, scorer_for
from groundhog.utils.population import Population, PopulationView
from groundhog.optimizers.simple import SimpleOptimizer
from groundhog.searches.rotation import RotationSearch
from groundhog.histories.folder import FolderAttemptHistory
from groundhog.histories.git import GitAttemptHistory, SyncPolicy
from groundhog.learnings.markdown import MarkdownLearnings
from groundhog.learnings.compacted import Compacted, make_llm_compactor
from groundhog.learnings.queue_wait import QueueWaitLearnings
from groundhog.acceptance.default import DefaultAcceptance
from groundhog.backends.mock import MockBackend
from groundhog.backends.gemini import GeminiBackend
from groundhog.backends.openai_compat import OpenAICompatibleBackend
from groundhog.backends.anthropic import AnthropicBackend
from groundhog.backends.claude_code import ClaudeCodeBackend
from groundhog.backends.copilot import CopilotBackend
from groundhog.backends.gemini_cli import GeminiCLIBackend
from groundhog.backends.opencode import OpenCodeBackend
from groundhog.backends.discover import discover_backends, auto_registry
from groundhog.strategies.improve import Improve
from groundhog.strategies.fresh import FreshApproach
from groundhog.strategies.cross_pollinate import CrossPollinate
from groundhog.strategies.analyse import Analyse
from groundhog.strategies.plan_approaches import PlanApproaches
from groundhog.strategies.agent import AgentStrategy
from groundhog.strategies.fresh_agent import FreshAgentStrategy
from groundhog.strategies.cross_pollinate_agent import CrossPollinateAgent
from groundhog.strategies.ab_test import ABTest
from groundhog.strategies.challenge import Challenge
from groundhog.strategies.discover import discover_strategies
from groundhog.agents.claude_code import ClaudeCodeAgentBackend
from groundhog.agents.gemini_cli import GeminiCliAgentBackend
from groundhog.agents.copilot import CopilotAgentBackend
from groundhog.agents.codex_cli import CodexCliAgentBackend
from groundhog.agents.opencode import OpenCodeAgentBackend
from groundhog.backends.discover import discover_agent_backends, auto_agent_registry
