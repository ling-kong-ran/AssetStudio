"""Runs in a game of Unreal: opens the screens that jobs.json of the project names and writes to out.json where every node is,
which ones take the focus, and what a script hears of what is done to them.

A job is {"screen": class, "nodes": {id: place}, "size": [w, h], "locale", "do": [[action, id or value]]}. "picture": path takes a picture of
the board in the world on which the screen lies. With "seen": path it lies on the screen of the player instead, where nobody
points at it, and the picture is what the player sees.
"""
import json
import traceback
from pathlib import Path

import unreal

ROOT = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
PAUSE = 5  # ticks until something that was done is laid out and painted
SIGNALS = ((unreal.Button, "on_clicked"), (unreal.CheckBox, "on_check_state_changed"), (unreal.Slider, "on_value_changed"),
           (unreal.EditableTextBox, "on_text_changed"), (unreal.ProgressBar, "on_value_changed"))


def key(name):
    made = unreal.Key()
    made.import_text(name)
    return made


def linear(color):
    return unreal.MathLibrary.conv_color_to_linear_color(unreal.Color(r=int(color[1:3], 16), g=int(color[3:5], 16), b=int(color[5:7], 16), a=255))


class Stage:
    """A screen, and somebody who points and types at it."""

    def __init__(self, player, job):
        self.player, self.nodes, self.size, self.heard = player, job["nodes"], job["size"], []
        library = unreal.get_default_object(unreal.WidgetLibrary)
        kind = unreal.load_class(None, job["screen"])
        if not kind:
            raise LookupError(f"there is no {job['screen']}")
        self.screen = library.call_method("Create", args=(self.player, kind, self.player))
        self.places = {node: self.screen.find_widget(place) for node, place in job["nodes"].items()}
        lost = [f"{node}: {job['nodes'][node]}" for node, widget in self.places.items() if not widget]
        if lost:
            raise LookupError(f"{job['screen']} has no {lost}")
        self.board = self.hand = None
        if "seen" in job:
            self.screen.add_to_viewport(0)
            return
        self.board = self.add(unreal.WidgetComponent)  # as large as its size, in units of the world
        self.board.set_tick_when_offscreen(True)
        self.board.set_background_color(unreal.LinearColor(0, 0, 0, 0))
        self.board.set_draw_size(unreal.Vector2D(*self.size))
        self.board.set_widget(self.screen)
        self.hand = self.add(unreal.WidgetInteractionComponent)
        # An owner that is told of a change makes its components anew, which throws the board away.
        self.hand.set_editor_property("interaction_source", unreal.WidgetInteractionSource.CUSTOM, unreal.PropertyAccessChangeNotifyMode.NEVER)

    def add(self, kind):
        return self.player.call_method("AddComponentByClass", args=(kind, True, unreal.Transform(), False))

    def listen(self):
        for node, widget in self.places.items():
            for kind, signal in SIGNALS:
                if isinstance(widget, kind):
                    getattr(widget, signal).add_callable(self.ear(node, kind))

    def ear(self, node, kind):
        if kind is unreal.Button:
            return lambda: self.heard.append([node, None])
        return lambda value: self.heard.append([node, str(value) if kind is unreal.EditableTextBox else value if isinstance(value, bool) else round(value, 4)])

    def rect(self, node):
        box = self.screen.rect_of(self.nodes[node])
        return [round(one, 3) for one in (box.min.x, box.min.y, box.max.x - box.min.x, box.max.y - box.min.y)]

    def point(self, node, across=0.5):
        left, top, width, height = self.rect(node)
        spot = unreal.Vector(0, self.size[0] / 2 - left - width * across, self.size[1] / 2 - top - height / 2)
        spot = self.board.get_world_transform().transform_location(spot)
        self.hand.set_custom_hit_result(unreal.HitResult(
            True, False, 0, 0, spot, spot, unreal.Vector(1, 0, 0), unreal.Vector(1, 0, 0), None, self.player, self.board, "None", "None", 0, 0, 0, spot + unreal.Vector(10, 0, 0), spot))

    def do(self, action, given):
        """hover, press, click: at the middle of a node. drag [id, from, to]: along a node, in shares of its width. key: its name. type: letters.
        text [id, words]: as the game sets it. paint [id, color]: gives a box or button another brush for when nothing is done to it, tint
        [id, color] a color besides its brushes. rename [id, words]: gives the variable for a text of a component other words. colors [ids]: hears the color in the middle of the upper edge of each."""
        button = key("LeftMouseButton")
        if action in ("hover", "press", "click", "drag"):
            node, *shares = given if action == "drag" else [given]
            self.point(node, *shares[:1])
            yield PAUSE
            if action != "hover":
                self.hand.press_pointer_key(button)
                yield PAUSE
            if action == "drag":
                self.point(node, shares[1])
                yield PAUSE
            if action in ("click", "drag"):
                self.hand.release_pointer_key(button)
        elif action == "focus":
            self.hand.set_focus(self.places[given])
        elif action == "key":
            self.hand.press_and_release_key(key(given))
        elif action == "type":
            for letter in given:
                self.hand.send_key_char(letter)
        elif action == "wait":
            yield given
        elif action == "on":
            self.places[given].set_is_checked(True)
        elif action == "disable":
            self.places[given].set_is_enabled(False)
        elif action == "set":
            self.places[given[0]].set_value(given[1])
        elif action == "text":
            self.places[given[0]].set_text(given[1])
        elif action == "paint":
            node, painted = self.places[given[0]], unreal.SlateBrush()
            painted.import_text(f"(DrawAs=RoundedBox,TintColor=(SpecifiedColor={linear(given[1]).export_text()}))")
            if isinstance(node, unreal.Button):
                style = node.get_editor_property("widget_style").copy()
                style.set_editor_property("normal", painted)
                node.set_style(style)
            else:
                node.set_brush(painted)
        elif action == "tint":
            node = self.places[given[0]]
            (node.set_background_color if isinstance(node, unreal.Button) else node.set_brush_color)(linear(given[1]))
        elif action == "rename":
            words = self.places[given[0]]
            part = words.get_outer().get_outer()
            part.set_editor_property(words.get_name() + "_Text", given[1])
            part.apply_settings()
            self.heard.append({given[0]: str(words.get_text())})
        elif action == "colors":
            self.heard.append(self.colors(given))
        elif action == "language":
            unreal.InternationalizationLibrary.set_current_language(given)
        else:
            raise ValueError(action)
        yield PAUSE

    def shown(self, widget):
        while widget:
            if not widget.is_visible():
                return False
            outer = widget.get_outer().get_outer() if widget.get_outer() else None
            widget = widget.get_parent() or (outer if isinstance(outer, unreal.UserWidget) else None)
        return True

    def told(self):
        nodes = {}
        for node, widget in self.places.items():
            got = nodes[node] = {"rect": self.rect(node), "visible": self.shown(widget), "class": widget.get_class().get_name(), "focused": widget.has_any_user_focus()}
            if isinstance(widget, unreal.CheckBox):
                got["on"] = widget.is_checked()
            if isinstance(widget, unreal.Slider):
                got["value"] = round(widget.get_value(), 4)
            if isinstance(widget, (unreal.EditableTextBox, unreal.TextBlock)):
                got["text"] = str(widget.get_text())
            got["focusable"] = widget.get_is_enabled() and (isinstance(widget, unreal.EditableTextBox)
                                                            or isinstance(widget, (unreal.Button, unreal.CheckBox, unreal.Slider)) and bool(widget.get_editor_property("is_focusable")))
        return nodes

    def colors(self, nodes):
        out = {}
        for node in nodes:
            left, top, width, height = self.rect(node)
            seen = unreal.RenderingLibrary.read_render_target_pixel(self.player, self.board.get_render_target(), round(left + width / 2), round(top + min(6, height / 2)))
            out[node] = f"#{seen.r:02X}{seen.g:02X}{seen.b:02X}"
        return out

    def close(self):
        if not self.board:
            return self.screen.remove_from_parent()
        self.board.set_widget(None)
        for component in (self.hand, self.board):
            component.call_method("K2_DestroyComponent", args=(self.player,))


def somebody():
    return next(p for p in unreal.ObjectIterator(unreal.PlayerController) if not p.get_name().startswith("Default__"))


def run(jobs, answers):
    player, size = somebody(), None
    for job in jobs:
        unreal.InternationalizationLibrary.set_current_language(job["locale"])
        if "seen" in job and job["size"] != size:
            size = job["size"]
            unreal.SystemLibrary.execute_console_command(player, "r.SetRes {}x{}w".format(*size))
            yield 10
        stage = Stage(player, job)
        yield 10
        stage.listen()
        first = [node for node, widget in stage.places.items() if widget.has_user_focus(stage.player)]
        answer = {"first": first, "before": stage.told(), "heard": stage.heard}
        for action, given in job.get("do", []):
            yield from stage.do(action, given)
        answers.append({**answer, "after": stage.told()})
        if "seen" in job:
            unreal.SystemLibrary.execute_console_command(player, f'Shot showui -nosuffix filename="{job["seen"]}"')
            yield 4
        if "picture" in job:
            file, painted = Path(job["picture"]), stage.board.get_render_target()
            # It has 8 bits a color, only its label says something else, and only with the right one it becomes a PNG.
            painted.set_editor_property("render_target_format", unreal.TextureRenderTargetFormat.RTF_RGBA8, unreal.PropertyAccessChangeNotifyMode.NEVER)
            unreal.RenderingLibrary.export_render_target(player, painted, str(file.parent), file.name)
        stage.close()
        yield 2


def main():
    for line in ("Editor.AsyncTextureCompilation 0", "DisableAllScreenMessages"):  # pictures are there when they are loaded, and nothing else is
        unreal.SystemLibrary.execute_console_command(None, line)
    jobs, answers = json.loads((ROOT / "jobs.json").read_text(encoding="utf-8")), []
    state = {"wait": 20, "steps": run(jobs, answers)}

    def tick(_):
        if state["wait"]:
            state["wait"] -= 1
            return
        done = None
        try:
            state["wait"] = next(state["steps"])
        except StopIteration:
            done = answers
        except Exception:
            done = {"error": traceback.format_exc(), "answers": answers}
        if done is not None:
            unreal.unregister_slate_post_tick_callback(handle)
            (ROOT / "out.json").write_text(json.dumps(done), encoding="utf-8")
            unreal.SystemLibrary.quit_game(somebody(), somebody(), unreal.QuitPreference.QUIT, True)

    handle = unreal.register_slate_post_tick_callback(tick)


main()
