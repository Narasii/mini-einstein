import math
import pygame
import numpy as np

pygame.init()

WIDTH, HEIGHT = 1400, 800
LEFT_W = WIDTH // 2
FPS = 60
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Mini Einstein — Learning Physics")
clock = pygame.time.Clock()

# Palette
DARK = (10, 14, 28)
PANEL = (16, 22, 42)
WHITE = (235, 240, 255)
CYAN = (80, 220, 255)
ORANGE = (255, 174, 90)
GREEN = (118, 230, 170)
GRID = (48, 58, 82)
RED = (255, 108, 130)

font = pygame.font.SysFont("consolas", 18)
small = pygame.font.SysFont("consolas", 14)
big = pygame.font.SysFont("consolas", 28, bold=True)

# Physics (artistically scaled pixels)
G = 520.0
DRAG = 0.10
REST = 0.82
BALL_R = 18
FLOOR_Y = HEIGHT - 55

ball_x = 150.0
ball_y = 150.0
ball_vx = 260.0
ball_vy = -240.0

# Screen-space observations are made for one flight between bounces.
observations = []
real_path = []
model_coeff = None
model_degree = 2
model_name = "y(t) = a t² + b t + c"
bounce_count = 0
segment_start = 0.0
current_segment_time = 0.0
error_score = 100.0
raw_error_history = []

# Active-curiosity experiment state
SHOT_START_X = 70.0
SHOT_START_Y = FLOOR_Y - BALL_R
SHOT_MIN_SPEED = 220.0
SHOT_MAX_SPEED = 540.0
SHOT_MIN_ANGLE = 25.0
SHOT_MAX_ANGLE = 145.0
UNC_COLS = 10
UNC_ROWS = 7
uncertainty = np.ones((UNC_ROWS, UNC_COLS), dtype=float)
prediction_error_map = np.zeros((UNC_ROWS, UNC_COLS), dtype=float)
sampled_cells = set()
shot_number = 0
active_angle = 55.0
active_speed = 430.0
current_shot_features = (active_angle, active_speed)
random_test_count = 0
random_coverage = set()
ai_discovery_shots = None
random_discovery_shots = None
all_trial_observations = []
target_marker = None


def polynomial_family_fit(times, heights):
    """Try simple polynomial laws and keep the best validated-looking model."""
    if len(times) < 3:
        return None, "collecting data...", 0

    best = None
    best_name = "collecting data..."
    best_error = float("inf")

    candidates = []
    if len(times) >= 3:
        candidates.append((1, "y(t) = a t + b"))
    if len(times) >= 4:
        candidates.append((2, "y(t) = a t² + b t + c"))
    if len(times) >= 6:
        candidates.append((3, "y(t) = a t³ + b t² + c t + d"))

    t = np.asarray(times, dtype=np.float64)
    y = np.asarray(heights, dtype=np.float64)

    for degree, name in candidates:
        try:
            coeff = np.polyfit(t, y, degree)
            pred = np.polyval(coeff, t)
            rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
            # A small complexity penalty lets the agent prefer the simplest model.
            penalty = degree * 0.03
            score = rmse + penalty
            if score < best_error:
                best_error = score
                best = coeff
                best_name = name
        except (np.linalg.LinAlgError, ValueError):
            pass

    return best, best_name, best_error


def predict_y(coeff, t):
    if coeff is None:
        return None
    return float(np.polyval(coeff, np.asarray(t)))


def draw_panel_text(text, x, y, color=WHITE, use_font=None):
    use_font = use_font or font
    screen.blit(use_font.render(text, True, color), (x, y))


def record_bounce(time_now):
    global bounce_count, observations, segment_start, model_coeff, model_name
    global shot_number, active_angle, active_speed
    bounce_count += 1
    observations = []
    segment_start = time_now
    model_coeff = None
    model_name = "y(t) = a t² + b t + c"

    update_uncertainty(error_score)
    random_guess_baseline_step()
    choose_curious_shot()

    shot_number += 1
    launch_shot(active_angle, active_speed)


def draw_ui():
    pygame.draw.rect(screen, PANEL, (0, 0, LEFT_W, HEIGHT))
    pygame.draw.rect(screen, (12, 17, 32), (LEFT_W, 0, LEFT_W, HEIGHT))
    pygame.draw.line(screen, GRID, (LEFT_W, 0), (LEFT_W, HEIGHT), 2)

    # Labels
    draw_panel_text("LIVE EXPERIMENT", 24, 18, CYAN, big)
    draw_panel_text("Bouncing body — local gravity", 24, 56, WHITE)
    draw_panel_text("AI SCIENTIST", LEFT_W + 24, 18, ORANGE, big)

    # Ground and walls
    pygame.draw.line(screen, GRID, (18, FLOOR_Y), (LEFT_W - 18, FLOOR_Y), 2)

    # Ball trail
    if len(real_path) > 1:
        pts = [(int(x), int(y)) for x, y in real_path[-350:]]
        if len(pts) > 1:
            pygame.draw.lines(screen, (70, 145, 220), False, pts, 2)

    # Ball and velocity marker
    pygame.draw.circle(screen, CYAN, (int(ball_x), int(ball_y)), BALL_R)
    pygame.draw.circle(screen, WHITE, (int(ball_x - 5), int(ball_y - 5)), 5)
    pygame.draw.line(
        screen, GREEN,
        (int(ball_x), int(ball_y)),
        (int(ball_x + ball_vx * 0.12), int(ball_y + ball_vy * 0.12)),
        3
    )

    # Right panel: 45% trajectory, 30% two side-by-side instruments, 25% readout.
    right_left = LEFT_W + 24
    right_right = WIDTH - 24

    top_zone_top = 58
    top_zone_bottom = 391
    middle_zone_top = 405
    middle_zone_bottom = 621
    bottom_zone_top = 635
    bottom_zone_bottom = HEIGHT - 18

    # Top zone — height versus time trajectory comparison
    chart_left = right_left + 42
    chart_right = right_right - 18
    chart_top = top_zone_top + 42
    chart_bottom = top_zone_bottom - 26

    pygame.draw.rect(screen, (9, 13, 25),
                     (right_left, top_zone_top,
                      right_right - right_left, top_zone_bottom - top_zone_top), 2)
    draw_panel_text("HEIGHT vs TIME — TRAJECTORY COMPARISON", right_left + 14,
                    top_zone_top + 12, CYAN)

    for i in range(6):
        y = chart_top + i * (chart_bottom - chart_top) / 5
        pygame.draw.line(screen, GRID, (chart_left, int(y)), (chart_right, int(y)), 1)
    for i in range(6):
        x = chart_left + i * (chart_right - chart_left) / 5
        pygame.draw.line(screen, GRID, (int(x), chart_top), (int(x), chart_bottom), 1)

    draw_panel_text("HEIGHT", right_left + 14, chart_top - 4, WHITE, small)
    draw_panel_text("TIME", chart_right - 38, chart_bottom + 8, WHITE, small)

    if observations:
        max_t = max(1.25, current_segment_time)
        real_points = []
        for t, height in observations:
            x = chart_left + (t / max_t) * (chart_right - chart_left)
            y = chart_bottom - min(1.0, height / 420.0) * (chart_bottom - chart_top)
            real_points.append((int(x), int(y)))
        if len(real_points) > 1:
            pygame.draw.lines(screen, CYAN, False, real_points, 3)

    if model_coeff is not None:
        max_t = max(1.25, current_segment_time)
        pred_points = []
        for i in range(80):
            t = i / 79 * max_t
            height = predict_y(model_coeff, t)
            if height is not None:
                x = chart_left + (t / max_t) * (chart_right - chart_left)
                y = chart_bottom - min(1.0, max(-0.2, height) / 420.0) * (chart_bottom - chart_top)
                pred_points.append((int(x), int(y)))
        if len(pred_points) > 1:
            pygame.draw.lines(screen, ORANGE, False, pred_points, 2)

    pygame.draw.circle(screen, CYAN, (right_left + 14, top_zone_bottom - 20), 5)
    draw_panel_text("Real", right_left + 24, top_zone_bottom - 28, WHITE, small)
    pygame.draw.circle(screen, ORANGE, (right_left + 85, top_zone_bottom - 20), 5)
    draw_panel_text("Predicted", right_left + 95, top_zone_bottom - 28, WHITE, small)

    # Middle zone — two separate panels
    middle_gap = 18
    middle_inner_left = right_left
    middle_inner_right = right_right
    middle_width = middle_inner_right - middle_inner_left
    heat_width = int(middle_width * 0.48)
    compare_width = middle_width - heat_width - middle_gap

    heat_box_left = middle_inner_left
    heat_box_right = heat_box_left + heat_width
    compare_box_left = heat_box_right + middle_gap
    compare_box_right = middle_inner_right

    pygame.draw.rect(screen, (9, 13, 25),
                     (heat_box_left, middle_zone_top,
                      heat_width, middle_zone_bottom - middle_zone_top), 2)
    pygame.draw.rect(screen, (9, 13, 25),
                     (compare_box_left, middle_zone_top,
                      compare_width, middle_zone_bottom - middle_zone_top), 2)

    draw_panel_text("UNCERTAINTY × ERROR", heat_box_left + 12,
                    middle_zone_top + 10, ORANGE, small)

    heat_left = heat_box_left + 24
    heat_right = heat_box_right - 24
    heat_top = middle_zone_top + 36
    heat_bottom = middle_zone_bottom - 18
    cell_w = (heat_right - heat_left) / UNC_COLS
    cell_h = (heat_bottom - heat_top) / UNC_ROWS

    acquisition_map = uncertainty * 0.75 + prediction_error_map * 1.25
    for row in range(UNC_ROWS):
        for col in range(UNC_COLS):
            value = float(np.clip(acquisition_map[row, col], 0.0, 1.0))
            color = (int(30 + 225 * value), int(45 + 100 * (1 - value)),
                     int(75 + 175 * (1 - value)))
            rect = (int(heat_left + col * cell_w), int(heat_top + row * cell_h),
                    max(1, int(cell_w)), max(1, int(cell_h)))
            pygame.draw.rect(screen, color, rect)

    if target_marker is not None:
        row, col = target_marker
        pygame.draw.rect(screen, WHITE,
                         (int(heat_left + col * cell_w), int(heat_top + row * cell_h),
                          int(cell_w), int(cell_h)), 2)

    draw_panel_text("SHOTS TO DISCOVER GRAVITY", compare_box_left + 12,
                    middle_zone_top + 10, GREEN, small)

    max_shots = max(20, shot_number + 5,
                    ai_discovery_shots or 20,
                    random_discovery_shots or 20)
    ai_value = ai_discovery_shots if ai_discovery_shots is not None else shot_number
    random_value = random_discovery_shots if random_discovery_shots is not None else random_test_count

    bar_x = compare_box_left + 138
    bar_width = compare_box_right - bar_x - 32
    ai_width = int((ai_value / max_shots) * bar_width)
    random_width = int((random_value / max_shots) * bar_width)

    first_bar_y = middle_zone_top + 62
    second_bar_y = middle_zone_top + 112
    pygame.draw.rect(screen, ORANGE, (bar_x, first_bar_y, ai_width, 28))
    pygame.draw.rect(screen, CYAN, (bar_x, second_bar_y, random_width, 28))
    draw_panel_text("Curious AI", compare_box_left + 12, first_bar_y + 5, WHITE, small)
    draw_panel_text("Random", compare_box_left + 12, second_bar_y + 5, WHITE, small)

    ai_label_x = min(compare_box_right - 28, bar_x + ai_width + 5)
    random_label_x = min(compare_box_right - 28, bar_x + random_width + 5)
    draw_panel_text(str(ai_value), ai_label_x, first_bar_y + 5, ORANGE, small)
    draw_panel_text(str(random_value), random_label_x, second_bar_y + 5, CYAN, small)

    # Bottom zone — equation, stats, and error score
    pygame.draw.rect(screen, (9, 13, 25),
                     (right_left, bottom_zone_top,
                      right_right - right_left, bottom_zone_bottom - bottom_zone_top), 2)

    bottom_y = bottom_zone_top + 18
    draw_panel_text("GUESS", right_left + 16, bottom_y, ORANGE, small)
    draw_panel_text(model_name, right_left + 82, bottom_y, WHITE)

    stats_y = bottom_y + 38
    draw_panel_text(f"Test shots: {shot_number}", right_left + 16, stats_y, WHITE, small)
    draw_panel_text(f"Launch: {active_angle:.1f}° @ {active_speed:.0f}", right_left + 210, stats_y, WHITE, small)
    draw_panel_text(f"Bins: {len(sampled_cells)} / {UNC_ROWS * UNC_COLS}", right_left + 440, stats_y, GREEN, small)

    score_label_y = stats_y + 38
    draw_panel_text("ERROR SCORE", right_left + 16, score_label_y, WHITE, small)

    score_bar_x = right_left + 130
    score_bar_y = score_label_y + 2
    score_bar_width = right_right - score_bar_x - 92
    pygame.draw.rect(screen, GRID, (score_bar_x, score_bar_y, score_bar_width, 22), 1)

    score_fill = int(np.clip(error_score, 0.0, 100.0) / 100.0 * score_bar_width)
    error_color = GREEN if error_score < 12 else (255, 220, 100) if error_score < 35 else RED
    pygame.draw.rect(screen, error_color, (score_bar_x, score_bar_y, score_fill, 22))
    draw_panel_text(f"{error_score:6.2f}%", right_right - 82, score_label_y - 3,
                    error_color, small)

def update_simulation(dt, time_now):
    global ball_x, ball_y, ball_vx, ball_vy, current_segment_time
    global model_coeff, model_name, error_score, observations

    current_segment_time = time_now - segment_start

    # Air resistance opposes motion.
    ax = -DRAG * ball_vx
    ay = G - DRAG * ball_vy
    ball_vx += ax * dt
    ball_vy += ay * dt
    ball_x += ball_vx * dt
    ball_y += ball_vy * dt

    bounced = False
    if ball_x - BALL_R < 0:
        ball_x = BALL_R
        ball_vx = abs(ball_vx) * 0.96
    if ball_x + BALL_R > LEFT_W:
        ball_x = LEFT_W - BALL_R
        ball_vx = -abs(ball_vx) * 0.96

    if ball_y + BALL_R >= FLOOR_Y:
        ball_y = FLOOR_Y - BALL_R
        if ball_vy > 0:
            ball_vy = -ball_vy * REST
            bounced = True

            # Horizontal floor jitter and reset if motion has nearly decayed.
            if abs(ball_vy) < 28:
                ball_vy = -520 * 0.62

            record_bounce(time_now)

    # Store observed height from floor, which avoids direct formula knowledge.
    height = FLOOR_Y - (ball_y + BALL_R)
    if not bounced:
        observations.append((current_segment_time, height))
        if len(observations) > 600:
            observations.pop(0)

    # Keep a maximum of 1.2 seconds of evidence for a readable real-time fit.
    while len(observations) > 2 and observations[-1][0] - observations[0][0] > 1.8:
        observations.pop(0)

    if len(observations) >= 4:
        times = [p[0] - observations[0][0] for p in observations]
        heights = [p[1] for p in observations]
        coeff, name, fit_error = polynomial_family_fit(times, heights)
        model_coeff = coeff
        model_name = name

        if model_coeff is not None:
            pred = np.polyval(model_coeff, np.asarray(times))
            rmse = float(np.sqrt(np.mean((pred - np.asarray(heights)) ** 2)))
            normalized = np.clip(rmse / 420.0 * 100.0, 0.0, 100.0)

            # Exponential smoothing makes the score feel live instead of twitchy.
            alpha = 0.035
            error_score = (1 - alpha) * error_score + alpha * normalized
            raw_error_history.append(error_score)

    if len(real_path) == 0:
        real_path.append((ball_x, ball_y))
    else:
        real_path.append((ball_x, ball_y))
        if len(real_path) > 350:
            real_path.pop(0)


def parameter_to_cell(angle, speed):
    col = int(np.clip((angle - SHOT_MIN_ANGLE) / (SHOT_MAX_ANGLE - SHOT_MIN_ANGLE) * UNC_COLS,
                      0, UNC_COLS - 1))
    row = int(np.clip((speed - SHOT_MIN_SPEED) / (SHOT_MAX_SPEED - SHOT_MIN_SPEED) * UNC_ROWS,
                      0, UNC_ROWS - 1))
    row = UNC_ROWS - 1 - row
    return row, col


def launch_shot(angle_degrees, speed, x=SHOT_START_X):
    global ball_x, ball_y, ball_vx, ball_vy, current_shot_features
    angle = math.radians(angle_degrees)
    ball_x = x
    ball_y = SHOT_START_Y
    ball_vx = speed * math.cos(angle)
    ball_vy = -speed * math.sin(angle)
    current_shot_features = (angle_degrees, speed)


def random_guess_baseline_step():
    global random_test_count, random_coverage, random_discovery_shots
    random_test_count += 1
    angle = float(np.random.uniform(SHOT_MIN_ANGLE, SHOT_MAX_ANGLE))
    speed = float(np.random.uniform(SHOT_MIN_SPEED, SHOT_MAX_SPEED))
    random_coverage.add(parameter_to_cell(angle, speed))

    if random_discovery_shots is None and len(random_coverage) >= 35:
        random_discovery_shots = random_test_count


def choose_curious_shot():
    """Choose the parameter bin with the strongest uncertainty/error signal."""
    global target_marker, active_angle, active_speed

    acquisition = uncertainty * 0.75 + prediction_error_map * 1.25

    # Preserve a small spread around high-error regions rather than repeating one bin.
    acquisition = acquisition + np.random.normal(0.0, 0.08, acquisition.shape)
    max_idx = np.unravel_index(np.argmax(acquisition), acquisition.shape)
    row, col = max_idx

    angle = SHOT_MIN_ANGLE + (col + 0.5) * (SHOT_MAX_ANGLE - SHOT_MIN_ANGLE) / UNC_COLS
    speed = SHOT_MIN_SPEED + ((UNC_ROWS - 1 - row) + 0.5) * (SHOT_MAX_SPEED - SHOT_MIN_SPEED) / UNC_ROWS
    speed = float(np.clip(speed, SHOT_MIN_SPEED, SHOT_MAX_SPEED))

    active_angle = float(angle)
    active_speed = speed
    target_marker = (row, col)


def update_uncertainty(shot_error):
    global uncertainty, ai_discovery_shots
    angle, speed = current_shot_features
    row, col = parameter_to_cell(angle, speed)

    uncertainty[row, col] *= 0.18
    uncertainty = np.maximum(uncertainty, 0.04)
    prediction_error_map[row, col] = shot_error

    # Spread newly observed error into neighboring parameter bins.
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            rr = row + dr
            cc = col + dc
            if 0 <= rr < UNC_ROWS and 0 <= cc < UNC_COLS:
                distance = abs(dr) + abs(dc)
                prediction_error_map[rr, cc] = max(
                    prediction_error_map[rr, cc], shot_error * (0.55 if distance == 1 else 0.82)
                )

    sampled_cells.add((row, col))
    if ai_discovery_shots is None and shot_number >= 3 and error_score < 12:
        ai_discovery_shots = shot_number


running = True
start_time = pygame.time.get_ticks() / 1000.0
launch_shot(active_angle, active_speed)

while running:
    dt = min(clock.tick(FPS) / 1000.0, 0.033)
    time_now = pygame.time.get_ticks() / 1000.0 - start_time

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_r:
                launch_shot(active_angle, active_speed)
                observations.clear()
                real_path.clear()
                raw_error_history.clear()
                model_coeff = None
                model_name = "y(t) = a t² + b t + c"
                bounce_count = 0
                shot_number = 0
                random_test_count = 0
                ai_discovery_shots = None
                random_discovery_shots = None
                uncertainty[:, :] = 1.0
                prediction_error_map[:, :] = 0.0
                sampled_cells.clear()
                random_coverage.clear()
                target_marker = None
                error_score = 100.0
                segment_start = time_now

    update_simulation(dt, time_now)
    draw_ui()
    pygame.display.flip()

pygame.quit()
