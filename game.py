import cv2
import mediapipe as mp
import pygame
import random
import sys
import os

def resource_path(relative_path):
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)
mp_draw = mp.solutions.drawing_utils

pygame.init()
WIDTH, HEIGHT = 800, 600
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Real Hand Tracking - Fruit Ninja")
clock = pygame.time.Clock()

WHITE = (255, 255, 255)
RED = (230, 50, 50)
GREEN = (0, 255, 0)
BLACK = (0, 0, 0)

FRUIT_IMAGES = {}
FRUIT_TYPES = ['apple', 'banana', 'orange']
for fruit_name in FRUIT_TYPES:
    img_path = resource_path(f"{fruit_name.capitalize()}.png")
    if os.path.exists(img_path):
        img = pygame.image.load(img_path).convert_alpha()
        FRUIT_IMAGES[fruit_name] = pygame.transform.scale(img, (90, 90))
    else:
        FRUIT_IMAGES[fruit_name] = None

KNIFE_IMAGE = None
knife_path = resource_path("Knife.png")
if os.path.exists(knife_path):
    img = pygame.image.load(knife_path).convert_alpha()
    KNIFE_IMAGE = pygame.transform.scale(img, (60, 60))

class Fruit:
    def __init__(self):
        self.type = random.choice(FRUIT_TYPES)
        self.x = random.randint(100, WIDTH - 100)
        self.y = HEIGHT
        self.radius = 40
        self.speed_y = random.randint(-18, -14)
        self.speed_x = random.randint(-3, 3)
        self.sliced = False
        self.image = FRUIT_IMAGES[self.type]

    def update(self):
        self.speed_y += 0.5
        self.x += self.speed_x
        self.y += self.speed_y

    def draw(self, surface):
        if self.image:
            if not self.sliced:
                surface.blit(self.image, (int(self.x) - 45, int(self.y) - 45))
            else:
                half_w = self.image.get_width() // 2
                h = self.image.get_height()
                left_half = self.image.subsurface(pygame.Rect(0, 0, half_w, h))
                right_half = self.image.subsurface(pygame.Rect(half_w, 0, half_w, h))
                surface.blit(left_half, (int(self.x) - 55, int(self.y) - 45))
                surface.blit(right_half, (int(self.x) + 15, int(self.y) - 45))
        else:
            if not self.sliced:
                pygame.draw.circle(surface, RED, (int(self.x), int(self.y)), self.radius)
            else:
                pygame.draw.circle(surface, RED, (int(self.x) - 20, int(self.y)), self.radius // 2)
                pygame.draw.circle(surface, RED, (int(self.x) + 20, int(self.y)), self.radius // 2)

cap = cv2.VideoCapture(0)

fruits = []
score = 0
font = pygame.font.SysFont("Arial", 30)
finger_x, finger_y = 0, 0

running = True
while running:
    screen.fill(BLACK)
    
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    success, frame = cap.read()
    if not success:
        print("Camera not found!")
        break

    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            index_tip = hand_landmarks.landmark[8]
            
            finger_x = int(index_tip.x * WIDTH)
            finger_y = int(index_tip.y * HEIGHT)
            
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    if random.random() < 0.03 and len(fruits) < 4:
        fruits.append(Fruit())

    for fruit in fruits[:]:
        fruit.update()
        fruit.draw(screen)

        if not fruit.sliced and finger_x > 0 and finger_y > 0:
            distance = ((fruit.x - finger_x)**2 + (fruit.y - finger_y)**2)**0.5
            if distance < fruit.radius:
                fruit.sliced = True
                score += 1

        if fruit.y > HEIGHT + 50:
            fruits.remove(fruit)

    if finger_x > 0 and finger_y > 0:
        if KNIFE_IMAGE:
            screen.blit(KNIFE_IMAGE, (finger_x - 10, finger_y - 50))
        else:
            pygame.draw.circle(screen, GREEN, (finger_x, finger_y), 12)

    score_text = font.render(f"Score: {score}", True, WHITE)
    screen.blit(score_text, (20, 20))

    pygame.display.flip()
    
    cv2.imshow("Webcam Hand Tracking (Press 'q' to exit)", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    clock.tick(60)

cap.release()
cv2.destroyAllWindows()
pygame.quit()
sys.exit()