"""Honest equivalent lab WITHOUT TensorFlow/Keras/OpenCV (not installed).
Pure-Python MLP (backprop, XOR) + PPM-style image ops (grayscale, Sobel edge).
Does NOT evidence TensorFlow/Keras/OpenCV hands-on use."""
import math, random
random.seed(7)
def sigmoid(x): return 1/(1+math.exp(-x))
# tiny MLP 2-4-1 for XOR
W1=[[random.uniform(-1,1) for _ in range(4)] for _ in range(2)]; b1=[0.0]*4
W2=[random.uniform(-1,1) for _ in range(4)]; b2=0.0
X=[(0,0),(0,1),(1,0),(1,1)]; Y=[0,1,1,0]
for epoch in range(4000):
    for (x,y) in zip(X,Y):
        h=[sigmoid(x[0]*W1[0][j]+x[1]*W1[1][j]+b1[j]) for j in range(4)]
        o=sigmoid(sum(h[j]*W2[j] for j in range(4))+b2); do=(o-y)*o*(1-o)
        for j in range(4):
            dh=do*W2[j]*h[j]*(1-h[j]); W2[j]-=0.5*do*h[j]
            W1[0][j]-=0.5*dh*x[0]; W1[1][j]-=0.5*dh*x[1]; b1[j]-=0.5*dh
        b2-=0.5*do
def predict(x):
    h=[sigmoid(x[0]*W1[0][j]+x[1]*W1[1][j]+b1[j]) for j in range(4)]
    return sigmoid(sum(h[j]*W2[j] for j in range(4))+b2)
def grayscale(px): return [[round(0.299*r+0.587*g+0.114*b) for r,g,b in row] for row in px]
def sobel(gray):
    out=[[0]*len(gray[0]) for _ in gray]
    for i in range(1,len(gray)-1):
        for j in range(1,len(gray[0])-1):
            gx=-gray[i-1][j-1]-2*gray[i][j-1]-gray[i+1][j-1]+gray[i-1][j+1]+2*gray[i][j+1]+gray[i+1][j+1]
            gy=-gray[i-1][j-1]-2*gray[i-1][j]-gray[i-1][j+1]+gray[i+1][j-1]+2*gray[i+1][j]+gray[i+1][j+1]
            out[i][j]=min(255,int(math.hypot(gx,gy)))
    return out
if __name__=='__main__':
    print('XOR preds',[round(predict(x),3) for x in X])
    img=[[(255,0,0),(0,255,0),(0,0,255)],[(10,10,10),(200,200,200),(10,10,10)],[(0,0,0),(255,255,255),(0,0,0)]]
    print('gray',grayscale(img)); print('sobel',sobel(grayscale(img)))
