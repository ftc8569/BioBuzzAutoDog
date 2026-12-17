"""The ball memory and the choice of what to chase."""

from pathlib import Path

from autodog.targeting import Ball, BallMap, Selector, TargetingConfig, TrackState, groups_of
from autodog.targeting_golden import lines

GOLDEN = Path(__file__).parent / "data" / "targeting_golden.txt"


def everywhere(x, y):
    return True


def nowhere(x, y):
    return False


def ball(i, x, y, color="Y"):
    return Ball(i, i, x, y, 0.0, 0.0, color, 0.0)


def test_a_ball_keeps_its_id_when_the_tracker_loses_it_for_a_moment():
    m = BallMap()
    first = m.update(0.0, [TrackState(7, 1.0, 1.0, color="Y")], everywhere)[0].id
    assert [b.id for b in m.update(0.3, [], everywhere)] == [first]  # hidden, still remembered
    again = m.update(0.4, [TrackState(8, 1.03, 1.0, color="Y")], everywhere)
    assert [(b.id, b.track_id) for b in again] == [(first, 8)]


def test_a_ball_in_view_that_is_not_seen_is_forgotten_and_one_out_of_view_is_kept():
    m = BallMap()
    m.update(0.0, [TrackState(1, 1.0, 1.0, color="Y")], everywhere)
    assert m.update(1.4, [], everywhere) and not m.update(1.6, [], everywhere)
    m.update(2.0, [TrackState(2, 1.0, 1.0, color="Y")], nowhere)
    assert m.update(5.9, [], nowhere) and not m.update(6.1, [], nowhere)


def test_a_ball_under_the_robot_is_forgotten():
    m = BallMap()
    m.update(0.0, [TrackState(1, 1.0, 1.0)], nowhere)
    assert not m.update(0.1, [], nowhere, lambda x, y: True)


def test_groups_are_balls_that_touch_through_a_chain():
    balls = [ball(1, 0, 0), ball(2, 0.25, 0), ball(3, 0.5, 0), ball(4, 2, 2)]
    assert [[b.id for b in g] for g in groups_of(balls, 0.3)] == [[1, 2, 3], [4]]


def test_closest_ball_does_not_flip_between_two_balls_at_the_same_distance():
    s = Selector()
    balls = [ball(1, 1.0, 0.0), ball(2, 0.0, 1.05)]
    assert s.select(balls, 0, 0).ball_id == 1
    balls[1].y = 0.9  # closer, but not by the margin
    assert s.select(balls, 0, 0).ball_id == 1
    balls[1].y = 0.6
    assert s.select(balls, 0, 0).ball_id == 2


def test_color_modes_take_only_their_color():
    balls = [ball(1, 0.5, 0, "Y"), ball(2, 1.0, 0, "R"), ball(3, 1.5, 0, "B")]
    assert Selector(mode="pollen").select(balls, 0, 0).ball_id == 1
    assert Selector(mode="nectar").select(balls, 0, 0).ball_id == 2
    assert Selector(TargetingConfig(nectar_colors=("B",)), "nectar").select(balls, 0, 0).ball_id == 3
    assert Selector(mode="nectar").select(balls[:1], 0, 0) is None


def test_a_far_group_is_chased_at_its_center_and_a_near_one_ball_by_ball():
    s = Selector(mode="group")
    group = [ball(1, 2.0, 0.1), ball(2, 2.2, -0.1), ball(3, 2.1, 0.0)]
    single = ball(4, 0.5, 0.0)  # closer, but the mode wants a group
    aim = s.select([*group, single], 0, 0)
    assert aim.kind == "group" and aim.count == 3 and abs(aim.x - 2.1) < 1e-9 and abs(aim.y) < 1e-9
    aim = s.select([*group, single], 1.3, 0.0)  # 0.8 m from the center
    assert aim.kind == "ball" and aim.ball_id == 1 and aim.count == 3
    aim = s.select([*group, single], 1.0, 0.0)  # 1.1 m: still ball by ball, inside the exit margin
    assert aim.kind == "ball"
    assert s.select([*group, single], 0.8, 0.0).kind == "group"


def test_group_mode_falls_back_to_the_closest_ball_without_a_group():
    aim = Selector(mode="pollen_group").select([ball(1, 1, 0), ball(2, 2, 2)], 0, 0)
    assert aim.kind == "ball" and aim.ball_id == 1 and aim.count == 1


def test_the_replay_for_the_robot_code_is_up_to_date():
    # If this fails: python -m autodog.targeting_golden tests/data/targeting_golden.txt, then port the change.
    assert GOLDEN.read_text().splitlines() == lines()


def test_balls_at_a_flower_and_balls_in_flight_are_not_chased():
    from autodog.targeting import Ball, Selector, TargetingConfig, flower_zones

    cfg = TargetingConfig.match(3.6576)
    (fx, fy, _), *_ = flower_zones(3.6576)
    at_flower = Ball(1, 1, fx + 0.05, fy - 0.10, 0.0, 0.0, "Y", 0.0)
    flying = Ball(2, 2, 1.0, 1.0, 4.0, 0.0, "Y", 0.0)
    rolling = Ball(3, 3, 3.0, 0.5, 0.6, 0.0, "Y", 0.0)
    robot = (fx, fy - 0.5)
    aim = Selector(cfg).select([at_flower, flying, rolling], *robot)
    assert aim.ball_id == 3, "the flower ball is closest, the flying one next: only the rolling one counts"
    assert Selector(cfg).select([at_flower, flying], *robot) is None
    assert Selector(TargetingConfig()).select([at_flower, flying, rolling], *robot).ball_id == 1
    # The four FLOWERS are the same under a quarter turn of the FIELD about its center.
    h = 3.6576 / 2
    turned = {(round(h - (y - h), 4), round(h + (x - h), 4)) for x, y, _ in flower_zones(3.6576)}
    assert turned == {(round(x, 4), round(y, 4)) for x, y, _ in flower_zones(3.6576)}
