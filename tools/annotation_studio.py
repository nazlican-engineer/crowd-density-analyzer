import json
from pathlib import Path
import cv2
import numpy as np
from PySide6.QtCore import Qt, QRectF, QPointF
from PySide6.QtGui import QColor, QPainter, QPen, QImage, QPixmap, QShortcut, QKeySequence
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QListWidget, QLabel, QMessageBox)

ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = ROOT / 'data/evaluation'
ANNOTATIONS_DIR = ROOT / 'data/annotations'
IMAGE_NAMES = ['medium.jpg', 'sparse.jpg', 'night.jpg', 'empty.jpg']

class Canvas(QWidget):
    def __init__(self, studio):
        super().__init__()
        self.studio = studio
        self.setMouseTracking(True)
        self.setMinimumSize(400, 300)
        self.pixmap = None
        self.zoom = 1.0
        self.offset = QPointF()
        self.selected = None
        self.pred_selected = None
        self.multi = set()
        self.pred_multi = set()
        self.drag = None
        self.preview = None
        self.hovered = None

    def reset(self):
        self.zoom = 1.0
        self.offset = QPointF()
        self.selected = self.pred_selected = None
        self.multi.clear(); self.pred_multi.clear()
        self.drag = self.preview = None
        self.hovered = None
        self.update()

    def transform_values(self):
        s = min(self.width()/self.pixmap.width(), self.height()/self.pixmap.height()) * self.zoom
        origin = QPointF((self.width()-self.pixmap.width()*s)/2, (self.height()-self.pixmap.height()*s)/2) + self.offset
        return s, origin

    def image_point(self, p):
        s, o = self.transform_values()
        p = (p-o)/s
        return QPointF(max(0,min(self.pixmap.width(),p.x())), max(0,min(self.pixmap.height(),p.y())))

    def view_rect(self, box):
        s,o = self.transform_values()
        x1,y1,x2,y2 = box
        return QRectF(o.x()+x1*s,o.y()+y1*s,(x2-x1)*s,(y2-y1)*s)

    def handles(self, box):
        r = self.view_rect(box)
        return [r.topLeft(), QPointF(r.center().x(),r.top()), r.topRight(), QPointF(r.right(),r.center().y()), r.bottomRight(), QPointF(r.center().x(),r.bottom()), r.bottomLeft(), QPointF(r.left(),r.center().y())]

    def hit_handle(self,p):
        if self.selected is not None and not self.multi and not self.pred_multi:
            for i,h in enumerate(self.handles(self.studio.boxes[self.selected])):
                if (p-h).manhattanLength() <= 10: return i
        return None

    def paintEvent(self,event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor('#20242b'))
        if self.pixmap is None: return
        s,o = self.transform_values()
        p.drawPixmap(QRectF(o.x(),o.y(),self.pixmap.width()*s,self.pixmap.height()*s),self.pixmap,QRectF(self.pixmap.rect()))
        if self.studio.show_predictions:
            for i,b in enumerate(self.studio.predictions):
                p.setPen(QPen(QColor('#ffd166' if i==self.pred_selected or i in self.pred_multi else '#4da3ff'),2))
                p.drawRect(self.view_rect(b))
        for i,b in enumerate(self.studio.boxes):
            if i==self.selected and self.preview and self.drag and self.drag[0] in ('move','resize'): b=self.preview
            p.setPen(QPen(QColor('#ffd166' if i in self.multi or i==self.selected or i==self.hovered else '#40ef80'),3 if i in (self.selected,self.hovered) or i in self.multi else 1.5))
            p.drawRect(self.view_rect(b))
        if self.selected is not None and not self.multi and not self.pred_multi:
            for h in self.handles(self.preview if self.preview and self.drag and self.drag[0] in ('move','resize') else self.studio.boxes[self.selected]):
                p.fillRect(QRectF(h.x()-4,h.y()-4,8,8),QColor('white'))
        if self.preview and self.drag and self.drag[0]=='draw':
            p.setPen(QPen(QColor('#40ef80'),2,Qt.PenStyle.DashLine))
            p.drawRect(self.view_rect(self.preview))

    def change_zoom(self,factor,anchor=None):
        if self.pixmap is None: return
        anchor = anchor or QPointF(self.width()/2,self.height()/2)
        s,o = self.transform_values()
        image = (anchor-o)/s
        self.zoom = max(0.5,min(12,self.zoom*factor))
        s,o = self.transform_values()
        self.offset += anchor-(o+image*s)
        self.update()
        self.studio.refresh()

    def wheelEvent(self,e):
        self.change_zoom(1.2 if e.angleDelta().y()>0 else 1/1.2,e.position())

    def mousePressEvent(self,e):
        if self.pixmap is None: return
        p=e.position()
        if e.button()==Qt.MouseButton.RightButton:
            self.drag=('pan',p,self.offset)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if e.button()!=Qt.MouseButton.LeftButton: return
        q=self.image_point(p)
        if e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            hit=self.hit_box(p)
            pred=self.hit_prediction(p)
            # Ctrl+Shift prioritizes predictions when boxes overlap.
            if pred is not None and (hit is None or e.modifiers() & Qt.KeyboardModifier.ShiftModifier):
                if self.pred_selected is not None: self.pred_multi.add(self.pred_selected); self.pred_selected=None
                self.pred_multi.symmetric_difference_update({pred})
            elif hit is not None:
                if self.selected is not None: self.multi.add(self.selected); self.selected=None
                self.multi.symmetric_difference_update({hit})
            self.update(); self.studio.refresh(); return
        self.multi.clear(); self.pred_multi.clear()
        h=self.hit_handle(p)
        if h is not None:
            self.drag=('resize',h,self.studio.boxes[self.selected][:])
        else:
            self.selected=None if e.modifiers() & Qt.KeyboardModifier.ShiftModifier and self.hit_prediction(p) is not None else self.hit_box(p)
            self.pred_selected=None
            if self.selected is not None:
                self.drag=('move',q,self.studio.boxes[self.selected][:])
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
            else:
                if self.studio.show_predictions:
                    self.pred_selected=next((i for i in reversed(range(len(self.studio.predictions))) if self.view_rect(self.studio.predictions[i]).contains(p)),None)
                if self.pred_selected is None and self.view_rect([0,0,self.pixmap.width(),self.pixmap.height()]).contains(p):
                    self.drag=('draw',q)
        self.update(); self.studio.refresh()

    def hit_prediction(self,p):
        if not self.studio.show_predictions: return None
        hits=[i for i,b in enumerate(self.studio.predictions) if self.view_rect(b).contains(p)]
        return min(hits,key=lambda i: self.view_rect(self.studio.predictions[i]).width()*self.view_rect(self.studio.predictions[i]).height()) if hits else None

    def hit_box(self,p):
        hits=[i for i,b in enumerate(self.studio.boxes) if self.view_rect(b).contains(p)]
        return min(hits,key=lambda i: self.view_rect(self.studio.boxes[i]).width()*self.view_rect(self.studio.boxes[i]).height()) if hits else None

    def leaveEvent(self,e):
        self.hovered=None
        self.update()
        super().leaveEvent(e)

    def mouseMoveEvent(self,e):
        if self.pixmap is None: return
        p=e.position(); q=self.image_point(p)
        if not self.drag:
            h=self.hit_handle(p)
            self.hovered=self.hit_box(p)
            cursors=[Qt.CursorShape.SizeFDiagCursor,Qt.CursorShape.SizeVerCursor,Qt.CursorShape.SizeBDiagCursor,Qt.CursorShape.SizeHorCursor]*2
            self.setCursor(cursors[h] if h is not None else Qt.CursorShape.SizeAllCursor if self.hovered is not None else Qt.CursorShape.CrossCursor)
            self.update()
            return
        mode=self.drag[0]
        if mode=='pan': self.offset=self.drag[2]+p-self.drag[1]
        elif mode=='draw':
            a=self.drag[1]; self.preview=[min(a.x(),q.x()),min(a.y(),q.y()),max(a.x(),q.x()),max(a.y(),q.y())]
        elif mode=='move':
            a,b=self.drag[1:]; dx=max(-b[0],min(self.pixmap.width()-b[2],q.x()-a.x())); dy=max(-b[1],min(self.pixmap.height()-b[3],q.y()-a.y()))
            self.preview=[b[0]+dx,b[1]+dy,b[2]+dx,b[3]+dy]
        elif mode=='resize':
            h,b=self.drag[1:]; b=b[:]
            if h in (0,6,7): b[0]=min(q.x(),b[2]-1)
            if h in (2,3,4): b[2]=max(q.x(),b[0]+1)
            if h in (0,1,2): b[1]=min(q.y(),b[3]-1)
            if h in (4,5,6): b[3]=max(q.y(),b[1]+1)
            self.preview=b
        self.update()

    def mouseReleaseEvent(self,e):
        if not self.drag: return
        mode=self.drag[0]
        if mode!='pan' and self.preview:
            b=[round(v) for v in self.preview]
            if b[2]>b[0] and b[3]>b[1]:
                if mode=='draw':
                    if self.view_rect(b).width()<3 or self.view_rect(b).height()<3:
                        self.drag=self.preview=None; self.update(); self.studio.refresh(); return
                    self.studio.remember(); self.studio.boxes.append(b); self.selected=len(self.studio.boxes)-1
                elif b!=self.studio.boxes[self.selected]:
                    self.studio.remember(); self.studio.boxes[self.selected]=b
        self.drag=self.preview=None
        self.unsetCursor(); self.update(); self.studio.refresh()

class AnnotationStudio(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Crowd Annotation Studio')
        self.resize(1250,800)
        self.boxes=[]; self.history=[]; self.predictions=[]; self.model=None
        self.index=-1; self.dirty=False; self.show_predictions=False
        root=QWidget(); self.setCentralWidget(root); layout=QVBoxLayout(root)
        bar=QHBoxLayout(); layout.addLayout(bar)
        self.canvas=Canvas(self)
        self.buttons={}
        for name,action in [('Delete',self.delete),('Undo',self.undo),('Save',self.save),('Previous',lambda:self.navigate(-1)),('Next',lambda:self.navigate(1)),('Zoom +',lambda:self.canvas.change_zoom(1.2)),('Zoom -',lambda:self.canvas.change_zoom(1/1.2)),('Reset',self.reset_view),('Predictions',self.toggle_predictions),('Accept Pred',self.accept_prediction)]:
            b=QPushButton(name); b.clicked.connect(action); bar.addWidget(b); self.buttons[name]=b
        for name in ('Predictions',): self.buttons[name].setCheckable(True)
        body=QHBoxLayout(); layout.addLayout(body,1)
        self.images=QListWidget(); self.images.addItems(IMAGE_NAMES); self.images.setMaximumWidth(170); body.addWidget(self.images); body.addWidget(self.canvas,1)
        self.status=QLabel(); layout.addWidget(self.status)
        self.setStyleSheet('QPushButton {padding: 7px; border: 1px solid #888; border-radius: 4px;} QPushButton:hover {background:#b9d8f5;color:#172334;} QPushButton:pressed {background:#719dcc;} QPushButton:checked {background:#2563eb;color:white;} QPushButton:disabled {color:#999;}')
        self.images.currentRowChanged.connect(self.load)
        for key,action in [('Ctrl+S',self.save),('Ctrl+Z',self.undo),('Delete',self.delete)]:
            shortcut=QShortcut(QKeySequence(key),self); shortcut.activated.connect(action)
        self.images.setCurrentRow(0)

    def refresh(self):
        self.status.setText(f'{IMAGE_NAMES[self.index] if self.index>=0 else ""} | People: {len(self.boxes)} | Selected: {len(self.canvas.multi)+int(self.canvas.selected is not None)} manual / {len(self.canvas.pred_multi)+int(self.canvas.pred_selected is not None)} predicted | Zoom: {self.canvas.zoom:.1f}x | {"Unsaved changes" if self.dirty else "Saved"}')
        self.buttons['Predictions'].setChecked(self.show_predictions)
        self.buttons['Delete'].setEnabled(self.canvas.selected is not None or bool(self.canvas.multi))
        self.buttons['Undo'].setEnabled(bool(self.history)); self.buttons['Accept Pred'].setEnabled(self.canvas.pred_selected is not None or bool(self.canvas.pred_multi))
        self.canvas.update()

    def reset_view(self): self.canvas.reset(); self.refresh()

    def remember(self): self.history.append([b[:] for b in self.boxes]); self.dirty=True

    def undo(self):
        if self.history: self.boxes=self.history.pop(); self.dirty=True; self.canvas.selected=None; self.canvas.multi.clear(); self.canvas.hovered=None; self.refresh()

    def delete(self):
        indices=set(self.canvas.multi)
        if self.canvas.selected is not None: indices.add(self.canvas.selected)
        if indices:
            self.remember()
            for i in sorted(indices,reverse=True): self.boxes.pop(i)
            self.canvas.selected=None; self.canvas.multi.clear(); self.canvas.hovered=None; self.refresh()

    def navigate(self,step): self.images.setCurrentRow(max(0,min(len(IMAGE_NAMES)-1,self.index+step)))

    def load(self,index):
        if index<0 or index==self.index: return
        old=self.index
        try:
            if self.dirty and not self.save(): raise RuntimeError('Previous image could not be saved.')
            name=IMAGE_NAMES[index]; image=cv2.imdecode(np.fromfile(str(IMAGE_DIR/name),dtype=np.uint8),cv2.IMREAD_COLOR)
            if image is None: raise ValueError('Image could not be loaded.')
            h,w=image.shape[:2]; path=ANNOTATIONS_DIR/(Path(name).stem+'.json'); boxes=[]
            if path.exists():
                data=json.loads(path.read_text(encoding='utf-8')); boxes=data['boxes']
                if data['people_count']!=len(boxes) or any(len(b)!=4 or not (0<=b[0]<b[2]<=w and 0<=b[1]<b[3]<=h) for b in boxes): raise ValueError('Invalid annotations.')
            rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
            pixmap=QPixmap.fromImage(QImage(rgb.data,w,h,rgb.strides[0],QImage.Format.Format_RGB888).copy())
        except Exception as e:
            QMessageBox.critical(self,'Load error',str(e)); self.images.blockSignals(True); self.images.setCurrentRow(old); self.images.blockSignals(False); return
        self.index=index; self.image=image; self.boxes=boxes; self.history=[]; self.dirty=False; self.predictions=[]; self.show_predictions=False
        self.canvas.pixmap=pixmap; self.canvas.reset(); self.refresh()

    def save(self):
        if self.index<0: return True
        try:
            name=IMAGE_NAMES[self.index]; h,w=self.image.shape[:2]; ANNOTATIONS_DIR.mkdir(parents=True,exist_ok=True)
            path=ANNOTATIONS_DIR/(Path(name).stem+'.json'); temp=path.with_suffix('.json.tmp')
            temp.write_text(json.dumps({'image':name,'image_width':w,'image_height':h,'people_count':len(self.boxes),'boxes':self.boxes},indent=2),encoding='utf-8'); temp.replace(path)
            self.dirty=False; self.refresh(); return True
        except Exception as e: QMessageBox.critical(self,'Save error',str(e)); return False

    def toggle_predictions(self):
        if self.index<0: return
        if not self.show_predictions and not self.predictions:
            try:
                from ultralytics import YOLO
                if self.model is None: self.model=YOLO(str(ROOT/'yolo11n.pt'))
                result=self.model(self.image,classes=[0],conf=0.03,verbose=False)[0]
                h,w=self.image.shape[:2]
                self.predictions=[[max(0,min(w,round(x1))),max(0,min(h,round(y1))),max(0,min(w,round(x2))),max(0,min(h,round(y2)))] for x1,y1,x2,y2 in result.boxes.xyxy.cpu().tolist()]
            except Exception as e: QMessageBox.critical(self,'Prediction error',str(e)); self.refresh(); return
        self.show_predictions=not self.show_predictions; self.canvas.pred_selected=None; self.canvas.pred_multi.clear(); self.refresh()

    def accept_prediction(self):
        indices=set(self.canvas.pred_multi)
        if self.canvas.pred_selected is not None: indices.add(self.canvas.pred_selected)
        additions=[]
        for i in sorted(indices):
            b=self.predictions[i][:]
            if b not in self.boxes and b not in additions and b[2]>b[0] and b[3]>b[1]: additions.append(b)
        if not additions: return
        if QMessageBox.question(self,'Accept predictions',f'Add {len(additions)} boxes? Check for overlapping duplicates first.')!=QMessageBox.StandardButton.Yes: return
        self.remember(); start=len(self.boxes); self.boxes.extend(additions)
        self.canvas.selected=None; self.canvas.multi=set(range(start,len(self.boxes)))
        self.canvas.pred_selected=None; self.canvas.pred_multi.clear(); self.refresh()

    def closeEvent(self,event):
        if self.dirty and not self.save(): event.ignore()
        else: event.accept()

if __name__=='__main__':
    app=QApplication([])
    window=AnnotationStudio(); window.show()
    app.exec()
