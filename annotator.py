#!/usr/bin/env python3
"""Qt-based bounding box annotation tool.

Classes  : 0=red  1=yellow  2=green  3=green_left  4=red_left
Format   : YOLO  (class_id  cx  cy  bw  bh,  normalized 0~1)
Usage    : python3 annotator.py [image_dir] [--label-dir DIR]
"""

import argparse
import glob
import os
import sys
from typing import List, Optional, Tuple

from PyQt5.QtCore import Qt, QRectF, QPointF, pyqtSignal
from PyQt5.QtGui import (
    QBrush, QColor, QCursor, QFont, QKeySequence, QPainter, QPen, QPixmap,
)
from PyQt5.QtWidgets import (
    QAction, QApplication, QDockWidget, QFileDialog, QGraphicsItem,
    QGraphicsPixmapItem, QGraphicsRectItem, QGraphicsScene,
    QGraphicsTextItem, QGraphicsView, QHBoxLayout, QLabel,
    QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
    QPushButton, QShortcut, QSizePolicy, QStatusBar, QToolBar,
    QVBoxLayout, QWidget,
)

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
CLASSES = ["red", "yellow", "green", "green_left", "red_left"]
CLASS_COLORS = [
    QColor(220,  50,  50),   # red
    QColor(230, 200,  20),   # yellow
    QColor( 40, 200,  40),   # green
    QColor( 20, 160,  20),   # green_left
    QColor(255,   0, 255),   # red_left
]
IMAGE_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff", "*.webp")
HANDLE_SIZE  = 12   # resize handle half-size (px in scene coords)
MIN_BOX_SIZE = 10   # minimum bbox side (px)
BOX_PEN_W    = 4    # bbox border thickness

# Zoom view: show this many bbox-widths/heights of context on each side
ZOOM_CONTEXT  = 2.0   # e.g. 2.0 → area = 5w × 5h centered on box
UNDO_MAX      = 50    # max undo history depth

# ─────────────────────────────────────────────────────────────────────────────
# BBoxItem
# ─────────────────────────────────────────────────────────────────────────────
class BBoxItem(QGraphicsRectItem):
    """Selectable, movable, resizable bounding box drawn in scene coordinates."""

    # Edge bitmask
    _TOP    = 0x01
    _BOTTOM = 0x02
    _LEFT   = 0x04
    _RIGHT  = 0x08

    def __init__(self, rect: QRectF, class_id: int):
        super().__init__()
        self.setPos(0, 0)          # pos always at origin → rect IS scene coords
        self.setRect(rect)
        self.class_id = class_id

        self.setFlags(
            QGraphicsItem.ItemIsSelectable |
            QGraphicsItem.ItemSendsGeometryChanges
        )
        self.setAcceptHoverEvents(True)
        self._resize_edge = 0
        self._press_pos: Optional[QPointF] = None
        self._orig_rect: Optional[QRectF] = None

        self._update_style()

    # ── Style ────────────────────────────────────────────────────────────────
    def _update_style(self):
        color = CLASS_COLORS[self.class_id % len(CLASS_COLORS)]
        pen = QPen(color, BOX_PEN_W)
        self.setPen(pen)
        fill = QColor(color)
        fill.setAlpha(30)
        self.setBrush(fill)

    def set_class(self, class_id: int):
        self.class_id = class_id
        self._update_style()

    def set_rect(self, rect: QRectF):
        self.setRect(rect)

    # ── Hit-test: which edge is pos near? ───────────────────────────────────
    def _edge_at(self, pos: QPointF) -> int:
        r = self.rect()
        edge = 0
        if abs(pos.y() - r.top())    < HANDLE_SIZE: edge |= self._TOP
        if abs(pos.y() - r.bottom()) < HANDLE_SIZE: edge |= self._BOTTOM
        if abs(pos.x() - r.left())   < HANDLE_SIZE: edge |= self._LEFT
        if abs(pos.x() - r.right())  < HANDLE_SIZE: edge |= self._RIGHT
        return edge

    def _cursor_for_edge(self, edge: int) -> Qt.CursorShape:
        diag1 = self._TOP | self._LEFT
        diag2 = self._BOTTOM | self._RIGHT
        diag3 = self._TOP | self._RIGHT
        diag4 = self._BOTTOM | self._LEFT
        if edge in (diag1, diag2): return Qt.SizeFDiagCursor
        if edge in (diag3, diag4): return Qt.SizeBDiagCursor
        if edge & (self._TOP | self._BOTTOM): return Qt.SizeVerCursor
        if edge & (self._LEFT | self._RIGHT): return Qt.SizeHorCursor
        return Qt.SizeAllCursor

    # ── Hover ────────────────────────────────────────────────────────────────
    def hoverMoveEvent(self, event):
        edge = self._edge_at(event.pos())
        self.setCursor(QCursor(self._cursor_for_edge(edge)))
        super().hoverMoveEvent(event)

    def hoverLeaveEvent(self, event):
        self.setCursor(QCursor(Qt.ArrowCursor))
        super().hoverLeaveEvent(event)

    # ── Mouse interaction ────────────────────────────────────────────────────
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            # Emit undo snapshot before any move/resize
            scene = self.scene()
            if isinstance(scene, AnnotationScene):
                scene.state_about_to_change.emit()
            self._resize_edge = self._edge_at(event.pos())
            self._press_pos  = event.scenePos()
            self._orig_rect  = QRectF(self.rect())
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._press_pos is None:
            return
        delta = event.scenePos() - self._press_pos
        r = QRectF(self._orig_rect)

        if self._resize_edge == 0:
            r.translate(delta)
        else:
            if self._resize_edge & self._TOP:    r.setTop(r.top()       + delta.y())
            if self._resize_edge & self._BOTTOM: r.setBottom(r.bottom() + delta.y())
            if self._resize_edge & self._LEFT:   r.setLeft(r.left()     + delta.x())
            if self._resize_edge & self._RIGHT:  r.setRight(r.right()   + delta.x())

        r = r.normalized()
        if r.width() >= MIN_BOX_SIZE and r.height() >= MIN_BOX_SIZE:
            self.set_rect(r)

    def mouseReleaseEvent(self, event):
        self._press_pos = None
        self._orig_rect = None
        super().mouseReleaseEvent(event)

    # ── Draw selection highlight ─────────────────────────────────────────────
    def paint(self, painter, option, widget=None):
        super().paint(painter, option, widget)
        if self.isSelected():
            r = self.rect()
            hs = HANDLE_SIZE
            color = CLASS_COLORS[self.class_id % len(CLASS_COLORS)]
            painter.setPen(QPen(Qt.white, 2))
            painter.setBrush(QBrush(color))
            for x in (r.left(), r.center().x(), r.right()):
                for y in (r.top(), r.center().y(), r.bottom()):
                    painter.drawRect(QRectF(x - hs/2, y - hs/2, hs, hs))


# ─────────────────────────────────────────────────────────────────────────────
# AnnotationScene
# ─────────────────────────────────────────────────────────────────────────────
class AnnotationScene(QGraphicsScene):
    bbox_created  = pyqtSignal(object)   # BBoxItem
    bbox_deleted  = pyqtSignal(object)
    selection_changed_item = pyqtSignal(object)  # BBoxItem or None
    state_about_to_change  = pyqtSignal()         # undo snapshot trigger

    def __init__(self):
        super().__init__()
        self._img_item:  Optional[QGraphicsPixmapItem] = None
        self._drawing    = False
        self._draw_start: Optional[QPointF] = None
        self._rubber:    Optional[QGraphicsRectItem] = None
        self._current_class = 0
        self._main_view = None   # set by MainWindow; only this view may draw new boxes
        self.selectionChanged.connect(self._on_selection_changed)

    def set_main_view(self, view):
        self._main_view = view

    # ── Image ────────────────────────────────────────────────────────────────
    def set_pixmap(self, pixmap: QPixmap):
        self.clear()
        self._img_item = QGraphicsPixmapItem(pixmap)
        self._img_item.setZValue(-1)
        self.addItem(self._img_item)
        self.setSceneRect(QRectF(pixmap.rect()))

    def img_size(self):
        if self._img_item:
            return self._img_item.pixmap().size()
        return None

    # ── Bbox management ──────────────────────────────────────────────────────
    def add_bbox(self, rect: QRectF, class_id: int) -> BBoxItem:
        item = BBoxItem(rect, class_id)
        self.addItem(item)
        return item

    def delete_selected(self):
        items = [i for i in self.selectedItems() if isinstance(i, BBoxItem)]
        if items:
            self.state_about_to_change.emit()
            for item in items:
                self.removeItem(item)
                self.bbox_deleted.emit(item)

    def all_bboxes(self) -> List[BBoxItem]:
        return [i for i in self.items() if isinstance(i, BBoxItem)]

    def set_current_class(self, class_id: int):
        self._current_class = class_id

    def set_selected_class(self, class_id: int):
        items = [i for i in self.selectedItems() if isinstance(i, BBoxItem)]
        if items:
            self.state_about_to_change.emit()
            for item in items:
                item.set_class(class_id)
                item.update()

    # ── Draw new bbox ─────────────────────────────────────────────────────────
    def _active_view(self):
        """Return the view whose viewport is currently under the mouse."""
        for v in self.views():
            if v.underMouse():
                return v
        return None

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            av = self._active_view()
            transform = av.transform() if av else self.views()[0].transform() if self.views() else __import__('PyQt5.QtGui', fromlist=['QTransform']).QTransform()
            item = self.itemAt(event.scenePos(), transform)
            if isinstance(item, BBoxItem):
                super().mousePressEvent(event)
                return
            # Only the main view is allowed to start drawing new boxes
            if self._main_view is not None and av is not self._main_view:
                super().mousePressEvent(event)
                return
            # Snapshot for undo before creating a new bbox
            self.state_about_to_change.emit()
            # Start drawing new bbox
            self._drawing    = True
            self._draw_start = event.scenePos()
            self._rubber     = QGraphicsRectItem(QRectF(self._draw_start, self._draw_start))
            color = CLASS_COLORS[self._current_class]
            self._rubber.setPen(QPen(color, 2, Qt.DashLine))
            self._rubber.setBrush(QBrush(Qt.NoBrush))
            self.addItem(self._rubber)
            self.clearSelection()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drawing and self._rubber and self._draw_start:
            r = QRectF(self._draw_start, event.scenePos()).normalized()
            self._rubber.setRect(r)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._drawing and self._rubber and self._draw_start:
            r = QRectF(self._draw_start, event.scenePos()).normalized()
            self.removeItem(self._rubber)
            self._rubber  = None
            self._drawing = False
            if r.width() >= MIN_BOX_SIZE and r.height() >= MIN_BOX_SIZE:
                item = self.add_bbox(r, self._current_class)
                item.setSelected(True)
                self.bbox_created.emit(item)
        super().mouseReleaseEvent(event)

    def _on_selection_changed(self):
        sel = [i for i in self.selectedItems() if isinstance(i, BBoxItem)]
        self.selection_changed_item.emit(sel[0] if sel else None)


# ─────────────────────────────────────────────────────────────────────────────
# AnnotationView
# ─────────────────────────────────────────────────────────────────────────────
class AnnotationView(QGraphicsView):
    def __init__(self, scene: AnnotationScene):
        super().__init__(scene)
        self.setRenderHint(QPainter.Antialiasing)
        self.setDragMode(QGraphicsView.NoDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

    def wheelEvent(self, event):
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        self.scale(factor, factor)

    def fit(self):
        self.fitInView(self.scene().sceneRect(), Qt.KeepAspectRatio)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Delete, Qt.Key_Backspace):
            self.scene().delete_selected()
        else:
            super().keyPressEvent(event)


# ─────────────────────────────────────────────────────────────────────────────
# MainWindow
# ─────────────────────────────────────────────────────────────────────────────
# Snapshot type: list of (class_id, QRectF) tuples
_Snapshot = List[Tuple[int, QRectF]]


class MainWindow(QMainWindow):
    def __init__(self, image_dir: str = "", label_dir: str = ""):
        super().__init__()
        self.setWindowTitle("TL Annotator")
        self.resize(1400, 900)

        self._image_dir = image_dir
        self._label_dir = label_dir
        self._image_paths: list = []
        self._current_idx = -1
        self._dirty = False
        self._history: List[_Snapshot] = []   # undo stack

        # Scene / View
        self._scene = AnnotationScene()
        self._view  = AnnotationView(self._scene)
        self._scene.set_main_view(self._view)
        self.setCentralWidget(self._view)

        self._scene.bbox_created.connect(lambda _: self._set_dirty())
        self._scene.bbox_deleted.connect(lambda _: self._set_dirty())
        self._scene.selection_changed_item.connect(self._on_selection)
        self._scene.state_about_to_change.connect(self._push_undo_state)

        self._build_toolbar()
        self._build_left_dock()
        self._build_right_dock()
        self._build_zoom_dock()

        self.statusBar().showMessage("Open an image folder (Ctrl+O)")

        # Shortcuts
        QShortcut(QKeySequence("Ctrl+S"), self, self._save_labels)
        QShortcut(QKeySequence("Ctrl+Z"), self, self._undo)
        QShortcut(QKeySequence("A"),      self, self._prev_image)
        QShortcut(QKeySequence("D"),      self, self._next_image)
        QShortcut(QKeySequence("F"),      self, self._view.fit)
        for i, _ in enumerate(CLASSES):
            QShortcut(QKeySequence(str(i + 1)), self,
                      lambda checked=False, idx=i: self._select_class(idx))

        if image_dir:
            self._load_dir(image_dir)

    # ── Undo ─────────────────────────────────────────────────────────────────
    def _push_undo_state(self):
        snapshot: _Snapshot = [
            (item.class_id, QRectF(item.rect()))
            for item in self._scene.all_bboxes()
        ]
        self._history.append(snapshot)
        if len(self._history) > UNDO_MAX:
            self._history.pop(0)

    def _undo(self):
        if not self._history:
            self.statusBar().showMessage("Nothing to undo")
            return
        snapshot = self._history.pop()
        # Remove all current bboxes
        for item in self._scene.all_bboxes():
            self._scene.removeItem(item)
        # Restore from snapshot
        for class_id, rect in snapshot:
            self._scene.add_bbox(rect, class_id)
        self._set_dirty()
        self.statusBar().showMessage(f"Undo  (steps remaining: {len(self._history)})")

    # ── Toolbar ───────────────────────────────────────────────────────────────
    def _build_toolbar(self):
        tb = self.addToolBar("Main")
        tb.setMovable(False)

        act_open = QAction("Open Folder", self)
        act_open.setShortcut("Ctrl+O")
        act_open.triggered.connect(self._open_dir)
        tb.addAction(act_open)

        act_save = QAction("Save (Ctrl+S)", self)
        act_save.triggered.connect(self._save_labels)
        tb.addAction(act_save)

        tb.addSeparator()

        act_undo = QAction("Undo (Ctrl+Z)", self)
        act_undo.triggered.connect(self._undo)
        tb.addAction(act_undo)

        tb.addSeparator()

        act_prev = QAction("◀ Prev (A)", self)
        act_prev.triggered.connect(self._prev_image)
        tb.addAction(act_prev)

        act_next = QAction("Next ▶ (D)", self)
        act_next.triggered.connect(self._next_image)
        tb.addAction(act_next)

        tb.addSeparator()
        act_fit = QAction("Fit View (F)", self)
        act_fit.triggered.connect(self._view.fit)
        tb.addAction(act_fit)

        tb.addSeparator()
        act_del = QAction("Delete Selected (Del)", self)
        act_del.triggered.connect(self._scene.delete_selected)
        tb.addAction(act_del)

    # ── Left dock: image list ─────────────────────────────────────────────────
    def _build_left_dock(self):
        dock = QDockWidget("Image List", self)
        dock.setAllowedAreas(Qt.LeftDockWidgetArea)
        dock.setFeatures(QDockWidget.DockWidgetMovable)

        self._img_list = QListWidget()
        self._img_list.currentRowChanged.connect(self._jump_to)
        dock.setWidget(self._img_list)
        self.addDockWidget(Qt.LeftDockWidgetArea, dock)
        dock.setMinimumWidth(200)

    # ── Right dock: class + bbox info ─────────────────────────────────────────
    def _build_right_dock(self):
        dock = QDockWidget("Class / Info", self)
        dock.setAllowedAreas(Qt.RightDockWidgetArea)
        dock.setFeatures(QDockWidget.DockWidgetMovable)

        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setSpacing(6)

        layout.addWidget(QLabel("<b>Current Class (1~5)</b>"))

        self._class_buttons: list = []
        for i, name in enumerate(CLASSES):
            btn = QPushButton(f"[{i+1}]  {name}")
            color = CLASS_COLORS[i]
            btn.setStyleSheet(
                f"QPushButton {{ background:{color.name()}; color:white; "
                f"font-weight:bold; border-radius:4px; padding:6px; }}"
                f"QPushButton:checked {{ border: 3px solid white; }}"
            )
            btn.setCheckable(True)
            btn.clicked.connect(lambda checked, idx=i: self._select_class(idx))
            layout.addWidget(btn)
            self._class_buttons.append(btn)

        layout.addSpacing(16)
        layout.addWidget(QLabel("<b>Change Selected Box Class</b>"))

        self._chg_buttons: list = []
        for i, name in enumerate(CLASSES):
            btn = QPushButton(f"Set  {name}")
            color = CLASS_COLORS[i]
            btn.setStyleSheet(
                f"QPushButton {{ border: 2px solid {color.name()}; "
                f"color:{color.name()}; border-radius:4px; padding:4px; }}"
            )
            btn.clicked.connect(lambda checked, idx=i: self._change_selected_class(idx))
            layout.addWidget(btn)
            self._chg_buttons.append(btn)

        layout.addSpacing(16)
        self._info_label = QLabel("No box selected")
        self._info_label.setWordWrap(True)
        layout.addWidget(self._info_label)

        layout.addStretch()
        dock.setWidget(w)
        self.addDockWidget(Qt.RightDockWidgetArea, dock)
        dock.setMinimumWidth(180)

        self._select_class(0)

    # ── Zoom dock: crop view of selected bbox ─────────────────────────────────
    def _build_zoom_dock(self):
        dock = QDockWidget("Zoom View (Selected Box)", self)
        dock.setAllowedAreas(Qt.RightDockWidgetArea | Qt.BottomDockWidgetArea)
        dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)

        self._zoom_view = AnnotationView(self._scene)
        self._zoom_view.setMinimumHeight(200)
        self._zoom_view.setMinimumWidth(180)
        # Disable wheel zoom in zoom view so it doesn't interfere
        self._zoom_view.wheelEvent = lambda e: None

        dock.setWidget(self._zoom_view)
        self.addDockWidget(Qt.RightDockWidgetArea, dock)
        self._zoom_dock = dock

    # ── Class selection ───────────────────────────────────────────────────────
    def _select_class(self, idx: int):
        self._scene.set_current_class(idx)
        for i, btn in enumerate(self._class_buttons):
            btn.setChecked(i == idx)
        self.statusBar().showMessage(f"Current class: {CLASSES[idx]}")

    def _change_selected_class(self, idx: int):
        self._scene.set_selected_class(idx)
        self._set_dirty()

    def _on_selection(self, item: Optional[BBoxItem]):
        if item is None:
            self._info_label.setText("No box selected")
            # Reset zoom view to full image
            self._zoom_view.fitInView(self._scene.sceneRect(), Qt.KeepAspectRatio)
            return

        r = item.rect()
        sz = self._scene.img_size()
        info = (
            f"Class: {CLASSES[item.class_id]}\n"
            f"x: {r.x():.0f}  y: {r.y():.0f}\n"
            f"w: {r.width():.0f}  h: {r.height():.0f}\n"
        )
        if sz:
            cx = (r.x() + r.width()  / 2) / sz.width()
            cy = (r.y() + r.height() / 2) / sz.height()
            bw = r.width()  / sz.width()
            bh = r.height() / sz.height()
            info += f"YOLO: {item.class_id} {cx:.4f} {cy:.4f} {bw:.4f} {bh:.4f}"
        self._info_label.setText(info)

        # Update zoom view: show bbox with context padding
        pad_x = r.width()  * ZOOM_CONTEXT
        pad_y = r.height() * ZOOM_CONTEXT
        zoom_rect = r.adjusted(-pad_x, -pad_y, pad_x, pad_y)
        # Clamp to scene bounds
        scene_rect = self._scene.sceneRect()
        zoom_rect = zoom_rect.intersected(scene_rect)
        if zoom_rect.isValid() and zoom_rect.width() > 0 and zoom_rect.height() > 0:
            self._zoom_view.fitInView(zoom_rect, Qt.KeepAspectRatio)

    # ── Directory / image loading ─────────────────────────────────────────────
    def _open_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Select Image Folder")
        if d:
            self._load_dir(d)

    def _load_dir(self, path: str):
        self._image_dir = path
        paths = []
        for ext in IMAGE_EXTS:
            paths.extend(glob.glob(os.path.join(path, ext)))
            paths.extend(glob.glob(os.path.join(path, ext.upper())))
        self._image_paths = sorted(set(paths))

        self._img_list.blockSignals(True)
        self._img_list.clear()
        for p in self._image_paths:
            self._img_list.addItem(os.path.basename(p))
        self._img_list.blockSignals(False)

        if not self._label_dir:
            self._label_dir = os.path.join(path, "labels")
        os.makedirs(self._label_dir, exist_ok=True)

        self.setWindowTitle(f"TL Annotator — {path}")
        if self._image_paths:
            self._jump_to(0)

    def _jump_to(self, idx: int):
        if not self._image_paths or idx < 0 or idx >= len(self._image_paths):
            return
        if self._dirty:
            self._save_labels()
        self._current_idx = idx
        self._history.clear()   # undo history is per-image
        self._img_list.blockSignals(True)
        self._img_list.setCurrentRow(idx)
        self._img_list.blockSignals(False)
        self._load_image(self._image_paths[idx])

    def _load_image(self, path: str):
        px = QPixmap(path)
        if px.isNull():
            self.statusBar().showMessage(f"Failed to load image: {path}")
            return
        self._scene.set_pixmap(px)
        self._load_labels(path)
        self._view.fit()
        self._zoom_view.fitInView(self._scene.sceneRect(), Qt.KeepAspectRatio)
        self._dirty = False
        name = os.path.basename(path)
        n = len(self._image_paths)
        self.statusBar().showMessage(
            f"[{self._current_idx + 1}/{n}]  {name}  "
            f"— {len(self._scene.all_bboxes())} boxes"
        )

    def _prev_image(self):
        self._jump_to(self._current_idx - 1)

    def _next_image(self):
        self._jump_to(self._current_idx + 1)

    # ── YOLO label I/O ────────────────────────────────────────────────────────
    def _label_path(self, image_path: str) -> str:
        name = os.path.splitext(os.path.basename(image_path))[0] + ".txt"
        return os.path.join(self._label_dir, name)

    def _load_labels(self, image_path: str):
        lp = self._label_path(image_path)
        if not os.path.exists(lp):
            return
        sz = self._scene.img_size()
        if sz is None:
            return
        W, H = sz.width(), sz.height()
        with open(lp, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls_id = int(parts[0])
                cx, cy, bw, bh = map(float, parts[1:])
                x = (cx - bw / 2) * W
                y = (cy - bh / 2) * H
                w = bw * W
                h = bh * H
                self._scene.add_bbox(QRectF(x, y, w, h), cls_id)

    def _save_labels(self):
        if self._current_idx < 0:
            return
        sz = self._scene.img_size()
        if sz is None:
            return
        W, H = sz.width(), sz.height()
        lines = []
        for item in self._scene.all_bboxes():
            r = item.rect()
            cx = (r.x() + r.width()  / 2) / W
            cy = (r.y() + r.height() / 2) / H
            bw = r.width()  / W
            bh = r.height() / H
            cx = max(0.0, min(1.0, cx))
            cy = max(0.0, min(1.0, cy))
            bw = max(0.0, min(1.0, bw))
            bh = max(0.0, min(1.0, bh))
            lines.append(f"{item.class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        lp = self._label_path(self._image_paths[self._current_idx])
        with open(lp, "w") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        self._dirty = False
        self.statusBar().showMessage(f"Saved: {os.path.basename(lp)}  ({len(lines)} boxes)")

    def _set_dirty(self):
        self._dirty = True

    # ── Close guard ───────────────────────────────────────────────────────────
    def closeEvent(self, event):
        if self._dirty:
            self._save_labels()
        event.accept()


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="TL Annotation Tool")
    ap.add_argument("image_dir", nargs="?", default="",
                    help="Image directory path")
    ap.add_argument("--label-dir", default="",
                    help="Label directory (default: image_dir/labels/)")
    args = ap.parse_args()

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = MainWindow(args.image_dir, args.label_dir)
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
