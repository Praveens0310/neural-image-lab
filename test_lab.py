from lab import predict,grayscale,sobel,X,Y
def test_all():
    assert all(abs(predict(x)-y)<0.15 for x,y in zip(X,Y))
    assert grayscale([[(255,255,255)]])==[[255]]
    assert sobel([[0,0,0],[0,255,0],[0,0,0]])[1][1]>=0
if __name__=='__main__': test_all(); print('tests passed')
