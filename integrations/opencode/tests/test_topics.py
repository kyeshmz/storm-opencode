from run_costorm import HERE, parse_args


def test_topic_titles_remain_short_and_distinct_from_instructions():
    directory = HERE / "topics"
    topics = [directory / "citrus-trees.txt", *sorted(directory.glob("[0-9][0-9]-*.txt"))]
    assert len(topics) == 7
    titles = [p.read_text().strip() for p in topics]
    assert len(set(titles)) == len(titles)
    for title in titles:
        assert len(title.splitlines()) == 1
        assert len(title) < 250
    brief = (directory / "citrus-trees-brief.md").read_text().lower()
    for requirement in ["canopy", "primary", "uncertainty", "measurements", "evaluate"]:
        assert requirement in brief


def test_generic_defaults_are_separate_from_optional_examples():
    args = parse_args(["--model", "fixture/model"])
    assert args.topic_file.name == "research-topic.txt"
    assert args.brief_file.name == "research-brief.md"
    assert args.topic_file.read_text().strip()
    brief = args.brief_file.read_text().lower()
    assert "citrus" not in brief
    for requirement in ["primary sources", "uncertainty", "retrieved text", "limitations", "scientific validation"]:
        assert requirement in brief


def test_quality_topics_are_distinct_and_cover_simulation_and_detection():
    directory = HERE / "topics/citrus-quality"
    topics = [directory / "overview.txt", *sorted(directory.glob("[0-9][0-9]-*.txt"))]
    titles = [p.read_text().strip() for p in topics]
    assert len(titles) == len(set(titles)) == 7
    assert all(len(title.splitlines()) == 1 and len(title) < 250 for title in titles)
    brief = (directory / "brief.md").read_text().lower()
    for term in ["ripeness", "damage", "decay", "ground truth", "simulation", "independent evaluation", "food safety"]:
        assert term in brief
