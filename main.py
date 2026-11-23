import pygame
import numpy
import OpenGL
OpenGL.ERROR_CHECKING = False
from OpenGL.GL import *
from OpenGL.GLU import *
import imgui
from imgui.integrations.pygame import PygameRenderer


pygame.init()

class Particle:
    m = 1

    def __init__(self, x) :
        self.x = x
        self.prevX = x.copy()
        self.v = numpy.array([0, 0, 0], dtype=float)
        self.a = numpy.array([0, 0, 0], dtype=float)
        self.f = numpy.array([0, 0, 0], dtype=float)
        self.isFixed = False
        self.g = numpy.array([0, 0, 0], dtype=float)

    def setMass(cls, m) :
        Particle.m = m

    def gInit(self) :
        self.g = numpy.array([0, 0, 0], dtype=float)


class Spring:
    kSpring = 0.5
    kDamping = 0.005

    def __init__(self, p1, p2) :
        self.p1: Particle = p1
        self.p2: Particle = p2
        self.restLength = numpy.linalg.norm(p1.x - p2.x)

    def setKSpring(cls, k) :
        cls.kSpring = k

    def setKDamping(cls, k) :
        cls.kDamping = k

    def length(self) :
        return numpy.linalg.norm(self.p1.x - self.p2.x)

class Face:
    def __init__(self, p1, p2, p3) :
        self.p1 : Particle = p1
        self.p2 : Particle = p2
        self.p3 : Particle = p3

class softbody(Particle, Spring):
    comp = 0

    def __init__(self) :
        self.vertices = []
        self.edges = []
        self.faces = []

        r = (1.0 + numpy.sqrt(5.0)) / 2.0
        vArray = numpy.array([
            [-1.0,   r, 0.0],
            [ 1.0,   r, 0.0],
            [-1.0,  -r, 0.0],
            [ 1.0,  -r, 0.0],
            [0.0, -1.0,   r],
            [0.0,  1.0,   r],
            [0.0, -1.0,  -r],
            [0.0,  1.0,  -r],
            [  r, 0.0, -1.0],
            [  r, 0.0,  1.0],
            [ -r, 0.0, -1.0],
            [ -r, 0.0,  1.0],
            ], dtype=float)

        i = 0
        while i < 12 :
            self.vertices.append(Particle(vArray[i]))
            i += 1

        eArray = numpy.array([
            [0, 1],
            [0, 5],
            [0, 7],
            [0, 10],
            [0, 11],
            [1, 5],
            [1, 7],
            [1, 8],
            [1, 9],
            [2, 3],
            [2, 4],
            [2, 6],
            [2, 10],
            [2, 11],
            [3, 4],
            [3, 6],
            [3, 8],
            [3, 9],
            [4, 5],
            [4, 9],
            [4, 11],
            [5, 9],
            [5, 11],
            [6, 7],
            [6, 8],
            [6, 10],
            [7, 8],
            [7, 10],
            [8, 9],
            [10, 11],
            ])
    
        i = 0
        while i < 30 :
            self.edges.append(Spring(self.vertices[eArray[i][0]], self.vertices[eArray[i][1]]))
            i += 1

        fArray = numpy.array([
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [5, 4, 9],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
            ])

        i = 0
        while i < 20 :
            self.faces.append(Face(self.vertices[fArray[i][0]], self.vertices[fArray[i][1]], self.vertices[fArray[i][2]]))
            i += 1    

        self.restVolume = 0
        for i in self.faces :
            self.restVolume +=  numpy.inner(numpy.linalg.cross(i.p1.x, i.p2.x), i.p3.x)
        self.restVolume /= 6
        self.volume = 0

    def center(self) :
        center = numpy.array([0, 0, 0], dtype=float)
        for i in self.vertices:
            center += i.x
        center /= 12
        return center

    def selectVertex(self, mouseX, mouseY, height) :
        v = self.vertices[0]
        lengthM = 999
        for i in self.vertices:
            if i.x[2] > self.center()[2] - 0.2:
                if numpy.linalg.norm(numpy.array([mouseX, height - mouseY], dtype=float) - gluProject(i.x[0], i.x[1], i.x[2])[0:2]) < lengthM:
                    v = i
                    lengthM = numpy.linalg.norm(numpy.array([mouseX, height - mouseY], dtype=float) - gluProject(i.x[0], i.x[1], i.x[2])[0:2])
        return v

    def forceApplyL(self, p) :
        p.f -= (self.center() - p.x) / numpy.linalg.norm(self.center() - p.x) * 0.1

    def forceApplyR(self, p) :
        p.f += (self.center() - p.x) / numpy.linalg.norm(self.center() - p.x) * 0.1
        
    def calculate(self) :
         for i in self.edges :
            dx = i.length() - i.restLength
            i.p1.f += (self.kSpring * dx * -1) * (i.p1.x - i.p2.x) / i.length()
            i.p2.f -= (self.kSpring * dx * -1) * (i.p1.x - i.p2.x) / i.length()
            i.p1.a = i.p1.f / self.m
            i.p2.a = i.p2.f / self.m

    def update(self, dt) :
        for i in self.vertices :
            if i.isFixed == False :
                i.prevX = i.x.copy()
                i.v += i.a * dt
                i.v *= (1 - self.kDamping)
                i.x += i.v * dt
            i.f = numpy.array([0, 0, 0], dtype=float)

    def draw(self, color) :
        glBegin(GL_TRIANGLES)
        for i in self.faces:
            
            u = i.p1.x - i.p2.x
            v = i.p1.x - i.p3.x
            n = numpy.linalg.cross(u, v)
            glNormal3dv(n)

            glColor3dv(color)
            glVertex3dv(i.p1.x)
            glVertex3dv(i.p2.x)
            glVertex3dv(i.p3.x)
        glEnd()

    def setComp(cls, c) :
        cls.comp = c

    def updateVolume(self) :
        self.volume = 0
        for i in self.faces :
            self.volume +=  numpy.inner(numpy.linalg.cross(i.p1.x, i.p2.x), i.p3.x)
        self.volume /= 6

    def XPBD(self, dt) :
        self.updateVolume()
        C = self.restVolume - self.volume

        for i in self.faces :
            i.p1.g += -1 * numpy.linalg.cross(i.p2.x, i.p3.x) / 6
            i.p2.g += -1 * numpy.linalg.cross(i.p3.x, i.p1.x) / 6
            i.p3.g += -1 * numpy.linalg.cross(i.p1.x, i.p2.x) / 6

        tComp = self.comp / (dt ** 2)

        denom = 0
        for i in self.vertices :
            if i.isFixed == False :
                denom += numpy.inner(i.g, i.g) / i.m 
        denom += tComp
        lam = -1 * C / denom

        for i in self.vertices :
            if i.isFixed == False :
                i.x += i.g / i.m * lam
            i.v = (i.x - i.prevX) / dt
            i.gInit()



#main
white = (255, 255, 255)

WIDTH, HEIGHT = 675, 600
screen = pygame.display.set_mode((WIDTH, HEIGHT), pygame.DOUBLEBUF|pygame.OPENGL)

clock = pygame.time.Clock()

draggingL = False
draggingR = False
run = True
PBDonOff = False

squishy = softbody()
squishy.vertices[6].isFixed = True

font = pygame.font.SysFont("malgungothic", 36)

#투영설정 및 조명
glEnable(GL_DEPTH_TEST)

for i in squishy.faces :
    u = i.p1.x - i.p2.x
    v = i.p1.x - i.p3.x
    n = numpy.linalg.cross(u, v)
    glNormal3dv(n)

glMatrixMode(GL_PROJECTION)
gluPerspective(45, (WIDTH/HEIGHT), 0.1, 50.0)

glMatrixMode(GL_MODELVIEW)
gluLookAt(
    0, 0, 7,
    0, 0, 0,
    0, 1, 0
)

glClearColor(1, 0.6, 0.6, 1.0)

glLightfv(GL_LIGHT0, GL_POSITION, [1.0, 0.0, 2.0, 0.0])
glLightfv(GL_LIGHT0, GL_AMBIENT, [0.1, 0.1, 0.1, 1.0])
glLightfv(GL_LIGHT0, GL_DIFFUSE, [0.4, 0.4, 0.4, 1.0])
glLightfv(GL_LIGHT0, GL_SPECULAR, [0.5, 0.5, 0.5, 1.0])

#pyimgui
imgui.create_context()
impl = PygameRenderer()

io = imgui.get_io()
io.display_size = WIDTH, HEIGHT

while True:
    dt = clock.tick(60) / 1000  # Convert to seconds

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            run = False
            break

        if event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:
                draggingL = True
            elif event.button == 3:
                draggingR = True

        if event.type == pygame.MOUSEBUTTONUP:
            if event.button == 1:
                draggingL = False
            elif event.button == 3:
                draggingR = False
        
        impl.process_event(event)
    impl.process_inputs()

    imgui.new_frame()

    if run == False :
        pygame.quit()
        break

    mouseX = pygame.mouse.get_pos()[0]
    mouseY = pygame.mouse.get_pos()[1]
    if draggingL == True:
        squishy.forceApplyL(squishy.selectVertex(mouseX, mouseY, HEIGHT))
    elif draggingR == True:
        squishy.forceApplyR(squishy.selectVertex(mouseX, mouseY, HEIGHT))

    
    glEnable(GL_LIGHTING)
    glEnable(GL_LIGHT0)
    squishy.calculate()
    squishy.update(dt)
    if PBDonOff :
        squishy.XPBD(dt)
    else :
        squishy.updateVolume()
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
    squishy.draw(white)
    
    imgui.begin("Information")
    KSchanged, KSvalue = imgui.slider_float(
        label="ks",
        value=squishy.kSpring,
        min_value=0.0,
        max_value=10.0,
        format="%.3f",
    )

    KDchanged, KDvalue = imgui.slider_float(
        label="kd",
        value=squishy.kDamping,
        min_value=0.0,
        max_value=1.0,
        format="%.3f",
        flags=imgui.SLIDER_FLAGS_LOGARITHMIC,
    )

    Cchanged, Cvalue = imgui.slider_float(
        label="comp",
        value=squishy.comp,
        min_value=0.0,
        max_value=1.0,
        format="%.3f",
        flags=imgui.SLIDER_FLAGS_LOGARITHMIC,
    )

    if KSchanged:
        print(f"KSpring: {KSvalue}")
        squishy.setKSpring(KSvalue)
    if KDchanged:
        print(f"KDamping: {KDvalue}")
        squishy.setKDamping(KDvalue)
    if Cchanged:
        print(f"Compliance: {Cvalue}")
        squishy.setComp(Cvalue)
        
    clicked, PBDonOff = imgui.checkbox("XPBD", PBDonOff)
    if clicked:
        print(f"XPBD: {PBDonOff}")

    imgui.text(f"V0 {squishy.restVolume:.8f}")
    imgui.text(f"V {squishy.volume:.8f}")
    E = numpy.abs(squishy.volume - squishy.restVolume) / numpy.abs(squishy.restVolume) * 100
    imgui.text(f"E {E:.8f}%")

    imgui.end()

    glDisable(GL_LIGHTING)
    imgui.render()
    impl.render(imgui.get_draw_data())
    
    pygame.display.flip()

    #파라미터 입력 및 적용 구현 듀가쟈!!!!
    #탄성력, 감쇠력, 컴플라이언스 입력
    #XPBD 온오프 + 부피 오차율 표시
