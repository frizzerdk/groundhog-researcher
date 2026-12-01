import dataclasses

from groundhog.base.strategy import Config, Strategy, param
from groundhog.strategies.agent import AgentAttempt, AgentConfig


@dataclasses.dataclass
class MyConfig(Config):
    rate: float = param(0.1, "learning rate")
    tags: list = param(["a"], "tags to apply")
    opts: dict = param({"k": 1}, "options")


class MyStrategy(Strategy):
    Config = MyConfig

    def __call__(self, toolkit, config=None):
        return self.config.merged(config)


def test_describe_lists_every_param_with_description():
    assert MyConfig().describe() == [("rate", 0.1, "learning rate"), ("tags", ["a"], "tags to apply"),
                                     ("opts", {"k": 1}, "options")]
    names = [n for n, _, d in AgentConfig().describe() if d]
    assert names == [f.name for f in dataclasses.fields(AgentConfig)]


def test_merged_overrides():
    base = MyConfig(rate=0.5)
    assert base.merged(None) is base
    m = base.merged({"tags": ["x"]})
    assert (m.rate, m.tags) == (0.5, ["x"])
    assert base.tags == ["a"]
    assert base.merged(MyConfig(rate=0.9)).rate == 0.9


def test_strategy_init_overrides_and_call_config():
    s = MyStrategy(rate=0.3)
    assert s.config.rate == 0.3 and s.name == "MyStrategy"
    assert s(None, {"rate": 0.7}).rate == 0.7
    assert s.config.rate == 0.3
    assert MyStrategy(MyConfig(rate=0.2), tags=["z"]).config.tags == ["z"]


def test_list_and_dict_defaults_not_shared():
    a, b = MyConfig(), MyConfig()
    a.tags.append("b")
    a.opts["k"] = 2
    assert b.tags == ["a"] and b.opts == {"k": 1}
    assert MyStrategy().config.tags is not MyStrategy().config.tags


def test_agent_attempt_name_follows_mode():
    assert AgentAttempt(mode="cross").name == "agent-cross"
    assert AgentAttempt().config.mode == "refine"
