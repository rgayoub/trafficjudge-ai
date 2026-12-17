import os
from collections import deque
import cv2


def signed_side(point: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    """
    Retourne le signe du produit vectoriel (B - A) x (P - A).
    Permet de savoir de quel cote de la ligne d'arret se trouve le point P.
    """
    return (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])


class ViolationJudgeEngine:
    """
    Moteur de decision commun aux approches Classique et IA.
    Detecte le franchissement de la ligne d'arret lorsque le feu est RED,
    evite les doublons par track_id et journalise les infractions.
    """

    def __init__(
        self,
        stop_line_cfg: dict,
        video_name: str,
        method_name: str,
        fps: float = 30.0,
        clips_dir: str = os.path.join("outputs", "clips"),
        save_clips: bool = False,
    ):
        self.a = tuple(map(float, stop_line_cfg["A"]))
        self.b = tuple(map(float, stop_line_cfg["B"]))
        self.video_name = video_name
        self.method_name = method_name
        self.fps = max(1.0, float(fps))
        self.clips_dir = clips_dir
        self.save_clips = save_clips

        self.prev_sides: dict[int, float] = {}
        self.violated_ids: set[int] = set()
        self.events: list[dict] = []

        # Buffer circulaire optionnel (~2 secondes avant l'infraction)
        self.frame_buffer: deque = deque(maxlen=int(self.fps * 2))

        if self.save_clips:
            os.makedirs(self.clips_dir, exist_ok=True)

    def _save_snapshot(self, frame_bgr, event_id: int, timestamp_s: float) -> str:
        filename = f"{os.path.splitext(self.video_name)[0]}_{self.method_name}_id{event_id}_{timestamp_s:.1f}s.jpg"
        out_path = os.path.join(self.clips_dir, filename)
        cv2.imwrite(out_path, frame_bgr)
        return out_path

    def update(
        self,
        tracked_objects: list[dict],
        light_state: str,
        timestamp_s: float,
        frame_bgr=None,
    ) -> list[dict]:
        """
        tracked_objects : liste de dicts {"id": int, "bbox": (x1, y1, x2, y2), "point": (cx, cy)}
        Retourne la liste des nouvelles infractions detectees sur cette frame.
        """
        if frame_bgr is not None and self.save_clips:
            self.frame_buffer.append(frame_bgr.copy())

        new_violations = []
        for obj in tracked_objects:
            track_id = int(obj["id"])
            pt = obj["point"]
            cur_side = signed_side(pt, self.a, self.b)

            if track_id in self.prev_sides:
                prev_side = self.prev_sides[track_id]
                crossed = (prev_side < 0 and cur_side >= 0) or (prev_side > 0 and cur_side <= 0)

                if crossed and light_state == "RED" and track_id not in self.violated_ids:
                    self.violated_ids.add(track_id)
                    evidence_path = ""
                    if frame_bgr is not None and self.save_clips:
                        evidence_path = self._save_snapshot(frame_bgr, track_id, timestamp_s)

                    event = {
                        "video": self.video_name,
                        "method": self.method_name,
                        "track_id": track_id,
                        "timestamp_s": round(float(timestamp_s), 2),
                        "light_state": light_state,
                        "point": [int(pt[0]), int(pt[1])],
                        "evidence": evidence_path,
                    }
                    self.events.append(event)
                    new_violations.append(event)

            self.prev_sides[track_id] = cur_side

        return new_violations