# bayes.py (Windows/OpenCV friendly, robust input & GUI tick)
# Search & Rescue with Bayes' Rule + Challenge Projects
# - Smarter searches (avoid retracing)
# - Planned vs Actual SEP and PoD in menu
# - Monte Carlo strategy comparison
#
# Requirements:
#   pip install numpy opencv-python

import sys
import random
import numpy as np

try:
    import cv2 as cv
except Exception:
    print("This program requires OpenCV (cv2). Install with:\n  pip install opencv-python", file=sys.stderr)
    raise

# ------------------ Config ------------------
MAP_FILE = 'cape_python.png'
SA1_CORNERS = (130, 265, 180, 315)  # (UL-X, UL-Y, LR-X, LR-Y)
SA2_CORNERS = (80, 255, 130, 305)
SA3_CORNERS = (105, 205, 155, 255)
WINDOW_NAME = 'Search Area'
RNG = np.random.default_rng()


# ------------------ Helpers ------------------
def ensure_map_exists():
    import os
    if os.path.exists(MAP_FILE):
        return
    img = np.full((400, 600, 3), 240, dtype=np.uint8)
    pts = np.array([[30,20],[60,50],[120,80],[180,110],[220,140],[260,180],[290,230],
                    [310,280],[330,330],[350,360],[380,380],[410,385],[440,380],
                    [470,360],[500,330],[520,290],[540,240],[560,200]], np.int32)
    cv.polylines(img, [pts], False, (160,160,160), 3)
    cv.putText(img, 'Search The Fisherman', (360,60), cv.FONT_HERSHEY_SIMPLEX, 1.0, (120,120,120), 2)
    cv.putText(img, 'Bay of Bengal', (340,120), cv.FONT_HERSHEY_SIMPLEX, 0.8, (170,170,170), 2)
    noise = RNG.integers(0, 15, size=img.shape, dtype=np.uint8)
    img = cv.subtract(img, noise)
    cv.imwrite(MAP_FILE, img)


def triangular_around(center, width=0.2, lo=0.0, hi=0.95):
    a = max(lo, center - width)
    b = min(hi, center + width)
    c = float(center)
    if b <= a:
        a = max(lo, c - 0.05); b = min(hi, c + 0.05)
        if b <= a: return float(np.clip(center, lo, hi))
    return random.triangular(a, b, c)


def combine_double_search_pod(pod):
    return 1.0 - (1.0 - pod) ** 2


def safe_input(prompt: str) -> str:
    """Robust input that survives EOF/INT and ignores empty lines."""
    while True:
        try:
            s = input(prompt)
        except EOFError:
            print("\nReceived EOF. Exiting.", flush=True)
            sys.exit(0)
        except KeyboardInterrupt:
            print("\nCancelled. Exiting.", flush=True)
            sys.exit(0)
        if s is None:
            continue
        s = s.strip()
        if s == "":
            # show a tiny GUI tick so the window stays responsive
            cv.waitKey(1)
            continue
        return s


# ------------------ Core Class ------------------
class Search:
    """Bayesian Search & Rescue game with 3 search areas."""
    def __init__(self, name):
        self.name = name
        ensure_map_exists()
        self.img = cv.imread(MAP_FILE, cv.IMREAD_COLOR)
        if self.img is None:
            print(f"Could not load map file {MAP_FILE}", file=sys.stderr)
            sys.exit(1)

        self.sa1 = self.img[SA1_CORNERS[1]:SA1_CORNERS[3], SA1_CORNERS[0]:SA1_CORNERS[2]]
        self.sa2 = self.img[SA2_CORNERS[1]:SA2_CORNERS[3], SA2_CORNERS[0]:SA2_CORNERS[2]]
        self.sa3 = self.img[SA3_CORNERS[1]:SA3_CORNERS[3], SA3_CORNERS[0]:SA3_CORNERS[2]]

        self.p1, self.p2, self.p3 = 0.2, 0.5, 0.3
        self.area_actual = 0
        self.sailor_actual = [0, 0]
        self.sep1 = self.sep2 = self.sep3 = 0.0
        self.plan1 = self.plan2 = self.plan3 = 0.0

        self._init_coord_sets()
        self.sailor_global_xy = self._choose_sailor_location(3)

    def _init_coord_sets(self):
        self.coords1_all = [(x, y) for y in range(self.sa1.shape[0]) for x in range(self.sa1.shape[1])]
        self.coords2_all = [(x, y) for y in range(self.sa2.shape[0]) for x in range(self.sa2.shape[1])]
        self.coords3_all = [(x, y) for y in range(self.sa3.shape[0]) for x in range(self.sa3.shape[1])]
        self.coords1_remain = set(self.coords1_all)
        self.coords2_remain = set(self.coords2_all)
        self.coords3_remain = set(self.coords3_all)

    def _area_total_pixels(self):
        return len(self.coords1_all)  # all areas are 50x50

    def _window_alive(self):
        try:
            prop = cv.getWindowProperty(WINDOW_NAME, cv.WND_PROP_VISIBLE)
            return prop > 0
        except Exception:
            return False

    def draw_map(self, last_known=(160, 290)):
        if not self._window_alive():
            cv.namedWindow(WINDOW_NAME, cv.WINDOW_AUTOSIZE)
        cv.line(self.img, (20, 370), (70, 370), (0, 0, 0), 2)
        cv.putText(self.img, '0', (8, 370), cv.FONT_HERSHEY_PLAIN, 1, (0, 0, 0))
        cv.putText(self.img, '50 Nautical Miles', (71, 370), cv.FONT_HERSHEY_PLAIN, 1, (0, 0, 0))
        for i, C in enumerate((SA1_CORNERS, SA2_CORNERS, SA3_CORNERS), start=1):
            cv.rectangle(self.img, (C[0], C[1]), (C[2], C[3]), (0, 0, 0), 1)
            cv.putText(self.img, str(i), (C[0] + 3, C[1] + 15), cv.FONT_HERSHEY_PLAIN, 1, 0)
        cv.putText(self.img, '+', last_known, cv.FONT_HERSHEY_PLAIN, 1, (0, 0, 255))
        cv.putText(self.img, '+ = Last Known Position', (274, 355), cv.FONT_HERSHEY_PLAIN, 1, (0, 0, 255))
        cv.putText(self.img, '* = Actual Position', (275, 370), cv.FONT_HERSHEY_PLAIN, 1, (255, 0, 0))
        cv.imshow(WINDOW_NAME, self.img)
        cv.moveWindow(WINDOW_NAME, 750, 10)
        cv.waitKey(1)  # keep GUI alive

    def _choose_sailor_location(self, num_search_areas):
        self.sailor_actual[0] = RNG.integers(0, self.sa1.shape[1])
        self.sailor_actual[1] = RNG.integers(0, self.sa1.shape[0])
        area = int(random.triangular(1, num_search_areas + 1))
        area = max(1, min(3, area))
        self.area_actual = area
        x_local, y_local = int(self.sailor_actual[0]), int(self.sailor_actual[1])
        if area == 1:
            x = x_local + SA1_CORNERS[0]; y = y_local + SA1_CORNERS[1]
        elif area == 2:
            x = x_local + SA2_CORNERS[0]; y = y_local + SA2_CORNERS[1]
        else:
            x = x_local + SA3_CORNERS[0]; y = y_local + SA3_CORNERS[1]
        return (int(x), int(y))

    def plan_next_effectiveness(self):
        self.plan1 = float(np.clip(RNG.uniform(0.25, 0.85), 0.15, 0.9))
        self.plan2 = float(np.clip(RNG.uniform(0.25, 0.85), 0.15, 0.9))
        self.plan3 = float(np.clip(RNG.uniform(0.25, 0.85), 0.15, 0.9))

    def calc_actual_effectiveness(self):
        self.sep1 = triangular_around(self.plan1, width=0.2, lo=0.2, hi=0.9)
        self.sep2 = triangular_around(self.plan2, width=0.2, lo=0.2, hi=0.9)
        self.sep3 = triangular_around(self.plan3, width=0.2, lo=0.2, hi=0.9)

    def _draw_from_remaining(self, area_remain_set, effectiveness_prob):
        n_total = len(area_remain_set)
        if n_total == 0 or effectiveness_prob <= 0:
            return set()
        k = max(1, int(n_total * effectiveness_prob))
        choices = list(area_remain_set)
        random.shuffle(choices)
        return set(choices[:k])

    def conduct_search(self, area_num, effectiveness_prob):
        loc_actual = (int(self.sailor_actual[0]), int(self.sailor_actual[1]))
        if area_num == 1:
            chosen = self._draw_from_remaining(self.coords1_remain, effectiveness_prob)
            self.coords1_remain -= chosen
            found = (self.area_actual == 1) and (loc_actual in chosen)
        elif area_num == 2:
            chosen = self._draw_from_remaining(self.coords2_remain, effectiveness_prob)
            self.coords2_remain -= chosen
            found = (self.area_actual == 2) and (loc_actual in chosen)
        else:
            chosen = self._draw_from_remaining(self.coords3_remain, effectiveness_prob)
            self.coords3_remain -= chosen
            found = (self.area_actual == 3) and (loc_actual in chosen)
        return ('Found in Area {}.'.format(area_num) if found else 'Not Found', chosen)

    def cumulative_sep(self, area_num):
        total = self._area_total_pixels()
        if area_num == 1:
            searched = total - len(self.coords1_remain)
        elif area_num == 2:
            searched = total - len(self.coords2_remain)
        else:
            searched = total - len(self.coords3_remain)
        return searched / float(total)

    def revise_target_probs(self):
        denom = self.p1 * (1 - self.sep1) + self.p2 * (1 - self.sep2) + self.p3 * (1 - self.sep3)
        denom = max(1e-12, float(denom))
        self.p1 = self.p1 * (1 - self.sep1) / denom
        self.p2 = self.p2 * (1 - self.sep2) / denom
        self.p3 = self.p3 * (1 - self.sep3) / denom

    def reset_round(self):
        cv.destroyAllWindows()
        self.__init__(self.name)


# ------------------ UI ------------------
def draw_menu(search_num, p_tuple, planned_tuple):
    p1, p2, p3 = p_tuple
    e1, e2, e3 = planned_tuple
    pod1, pod2, pod3 = p1 * e1, p2 * e2, p3 * e3
    print(f"\nSearch {search_num}", flush=True)
    print("\nChoose next areas to search:", flush=True)
    print("0 - Quit", flush=True)
    print(f"1 - Search Area 1 twice      (PoD ≈ {combine_double_search_pod(pod1):.3f})", flush=True)
    print(f"2 - Search Area 2 twice      (PoD ≈ {combine_double_search_pod(pod2):.3f})", flush=True)
    print(f"3 - Search Area 3 twice      (PoD ≈ {combine_double_search_pod(pod3):.3f})", flush=True)
    print(f"4 - Search Areas 1 & 2       (PoD ≈ {pod1 + pod2:.3f})", flush=True)
    print(f"5 - Search Areas 1 & 3       (PoD ≈ {pod1 + pod3:.3f})", flush=True)
    print(f"6 - Search Areas 2 & 3       (PoD ≈ {pod2 + pod3:.3f})", flush=True)
    print("7 - Start Over", flush=True)
    print("8 - Monte Carlo compare strategies (10,000 runs)", flush=True)
    print("9 - Show cumulative effectiveness so far", flush=True)


def show_cumulative(app: Search):
    print("\nCumulative search effectiveness so far:", flush=True)
    print(f"E1_total = {app.cumulative_sep(1):.3f}, E2_total = {app.cumulative_sep(2):.3f}, E3_total = {app.cumulative_sep(3):.3f}", flush=True)


# ------------------ Monte Carlo ------------------
def monte_carlo_compare(runs=10_000, seed=None):
    if seed is not None:
        random.seed(seed); np.random.seed(seed)

    def simulate_one(strategy):
        app = Search('Sim')
        search_num = 1
        while True:
            app.plan_next_effectiveness()
            app.calc_actual_effectiveness()
            ps = (app.p1, app.p2, app.p3)
            if strategy == 'double_best':
                best = int(np.argmax(ps)) + 1
                r1, _ = app.conduct_search(best, app.sep1 if best == 1 else app.sep2 if best == 2 else app.sep3)
                if r1.startswith("Found"): return search_num
                r2, _ = app.conduct_search(best, app.sep1 if best == 1 else app.sep2 if best == 2 else app.sep3)
                if r2.startswith("Found"): return search_num
                app.sep1 = app.sep1 if best == 1 else 0.0
                app.sep2 = app.sep2 if best == 2 else 0.0
                app.sep3 = app.sep3 if best == 3 else 0.0
            else:
                order = np.argsort(ps)[::-1]
                a, b = int(order[0]) + 1, int(order[1]) + 1
                r1, _ = app.conduct_search(a, app.sep1 if a == 1 else app.sep2 if a == 2 else app.sep3)
                if r1.startswith("Found"): return search_num
                r2, _ = app.conduct_search(b, app.sep1 if b == 1 else app.sep2 if b == 2 else app.sep3)
                if r2.startswith("Found"): return search_num
                app.sep1 = app.sep1 if a == 1 or b == 1 else 0.0
                app.sep2 = app.sep2 if a == 2 or b == 2 else 0.0
                app.sep3 = app.sep3 if a == 3 or b == 3 else 0.0
            app.revise_target_probs()
            search_num += 1
            if search_num > 50:  # safety
                return 50

    results_A = [simulate_one('double_best') for _ in range(runs)]
    results_B = [simulate_one('split_best') for _ in range(runs)]
    avg_A = sum(results_A) / len(results_A)
    avg_B = sum(results_B) / len(results_B)
    return avg_A, avg_B


# ------------------ Main ------------------
def main():
    app = Search('Cape_Python')
    app.draw_map(last_known=(160, 290))

    sailor_x, sailor_y = app.sailor_global_xy

    print("-" * 70, flush=True)
    print("\nInitial Target Probabilities (P):", flush=True)
    print(f"P1 = {app.p1:.3f}, P2 = {app.p2:.3f}, P3 = {app.p3:.3f}", flush=True)

    search_num = 1

    while True:
        # Keep GUI responsive
        cv.waitKey(1)
        if not app._window_alive():
            # If user closed the window, re-show it
            app.draw_map(last_known=(160, 290))

        app.plan_next_effectiveness()
        print(f"\nPlanned Search Effectiveness (forecast) for Search {search_num}:", flush=True)
        print(f"E1_plan = {app.plan1:.3f}, E2_plan = {app.plan2:.3f}, E3_plan = {app.plan3:.3f}", flush=True)

        draw_menu(search_num, (app.p1, app.p2, app.p3), (app.plan1, app.plan2, app.plan3))

        choice = safe_input("Choice: ")
        if choice == "0":
            print("Goodbye.", flush=True)
            sys.exit(0)
        if choice == "7":
            print("\nRestarting game...", flush=True)
            app.reset_round()
            return main()
        if choice == "8":
            print("\nRunning Monte Carlo simulations...", flush=True)
            avg_A, avg_B = monte_carlo_compare(runs=10_000)
            print(f"\nAverage searches to find the sailor over 10,000 runs:", flush=True)
            print(f" - Double in single best-P area: {avg_A:.3f}", flush=True)
            print(f" - Split between two best-P areas: {avg_B:.3f}", flush=True)
            continue
        if choice == "9":
            show_cumulative(app)
            continue
        if choice not in {"1","2","3","4","5","6"}:
            print("\nSorry, that isn't a valid choice.", file=sys.stderr, flush=True)
            continue

        choice = int(choice)
        app.calc_actual_effectiveness()
        a1 = a2 = a3 = 0.0
        results = []

        def draw_found_and_restart(msgs):
            cv.circle(app.img, (sailor_x, sailor_y), 3, (255, 0, 0), -1)
            cv.imshow(WINDOW_NAME, app.img)
            # brief show but keep GUI responsive
            for _ in range(800):
                cv.waitKey(1)
            print("\nSearch {} Results: {}".format(search_num, " | ".join(msgs)), flush=True)
            print("\nYou found the sailor! 🎉", flush=True)
            app.reset_round()
            return main()

        if choice in (1, 2, 3):
            area = choice
            eff = app.sep1 if area == 1 else app.sep2 if area == 2 else app.sep3
            r1, _ = app.conduct_search(area, eff); results.append(r1)
            if r1.startswith("Found"): return draw_found_and_restart(results)
            r2, _ = app.conduct_search(area, eff); results.append(r2)
            if r2.startswith("Found"): return draw_found_and_restart(results)
            if area == 1: a1 = app.sep1
            elif area == 2: a2 = app.sep2
            else: a3 = app.sep3
        else:
            pairs = {4: (1, 2), 5: (1, 3), 6: (2, 3)}
            a, b = pairs[choice]
            eff_a = app.sep1 if a == 1 else app.sep2 if a == 2 else app.sep3
            eff_b = app.sep1 if b == 1 else app.sep2 if b == 2 else app.sep3
            r1, _ = app.conduct_search(a, eff_a); results.append(r1)
            if r1.startswith("Found"): return draw_found_and_restart(results)
            r2, _ = app.conduct_search(b, eff_b); results.append(r2)
            if r2.startswith("Found"): return draw_found_and_restart(results)
            if a == 1 or b == 1: a1 = app.sep1
            if a == 2 or b == 2: a2 = app.sep2
            if a == 3 or b == 3: a3 = app.sep3

        app.sep1, app.sep2, app.sep3 = a1, a2, a3

        print(f"\nSearch {search_num} Results: {results[0]} | {results[1]}", flush=True)
        print(f"Actual Search Effectiveness this turn (E): E1 = {app.sep1:.3f}, E2 = {app.sep2:.3f}, E3 = {app.sep3:.3f}", flush=True)

        app.revise_target_probs()
        print(f"\nNew Target Probabilities (P) for next search:", flush=True)
        print(f"P1 = {app.p1:.3f}, P2 = {app.p2:.3f}, P3 = {app.p3:.3f}", flush=True)

        search_num += 1
        cv.waitKey(1)


if __name__ == '__main__':
    main()
