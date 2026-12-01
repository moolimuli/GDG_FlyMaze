訓練地圖組（Stage C）：只用來訓練；驗證地圖不可放進來。
generator seed=2026  count=16  timeout = ceil(route mm / 7) + 2 s
S=起點 F=食物 *=最短路線 o=岔路/死路 .=牆

custom_train_01  route 60 mm  timeout 11 s  dead-end cells 0
y3  . * * F
y2  . * . .
y1  . * . .
y0  S * . .

custom_train_02  route 100 mm  timeout 17 s  dead-end cells 2
y4  . . . . . o . .
y3  . . . . * * * F
y2  . . . . * . o .
y1  . . . . * . . .
y0  S * * * * . . .

custom_train_03  route 120 mm  timeout 20 s  dead-end cells 4
y6  S * * * . . . .
y5  . . . * . . . .
y4  . . . * . . . .
y3  . . . * . * * F
y2  . . . * * * . .
y1  . . . . . o . .
y0  . . . o o o . .

custom_train_04  route 90 mm  timeout 15 s  dead-end cells 4
y4  S * * * . .
y3  . . . * * *
y2  . . . o . *
y1  . o o o . *
y0  . . . . . F

custom_train_05  route 100 mm  timeout 17 s  dead-end cells 0
y2  . . . . . . . . .
y1  S * * * * . . . F
y0  . . . . * * * * *

custom_train_06  route 60 mm  timeout 11 s  dead-end cells 2
y3  S * * * .
y2  . . . * .
y1  . . . * F
y0  . . o o .

custom_train_07  route 70 mm  timeout 12 s  dead-end cells 0
y2  . . . F *
y1  . . . . *
y0  S * * * *

custom_train_08  route 110 mm  timeout 18 s  dead-end cells 4
y4  S * * * . . . . . . .
y3  . . . * . . . . . . .
y2  . . . * . . . . . . .
y1  . . . * * * * * o o .
y0  . . . . . . . F . o o

custom_train_09  route 60 mm  timeout 11 s  dead-end cells 1
y2  . o * * F
y1  . . * . .
y0  S * * . .

custom_train_10  route 80 mm  timeout 14 s  dead-end cells 2
y5  . F * *
y4  . . . *
y3  . . . *
y2  S * * *
y1  . . . o
y0  . . . o

custom_train_11  route 80 mm  timeout 14 s  dead-end cells 1
y4  S * . . .
y3  . * . . .
y2  o * . . .
y1  . * * * *
y0  . . . . F

custom_train_12  route 60 mm  timeout 11 s  dead-end cells 5
y3  . o . * * F
y2  S * * * . .
y1  . . . o . .
y0  . . . o o o

custom_train_13  route 80 mm  timeout 14 s  dead-end cells 3
y6  F * *
y5  . . *
y4  . . *
y3  . . *
y2  S * *
y1  . o .
y0  o o .

custom_train_14  route 60 mm  timeout 11 s  dead-end cells 0
y4  . * F
y3  . * .
y2  . * .
y1  . * .
y0  S * .

custom_train_15  route 120 mm  timeout 20 s  dead-end cells 2
y3  . . . . * * * . .
y2  S * * * * . * . .
y1  . . . . . . * . .
y0  . . . . F * * o o

custom_train_16  route 70 mm  timeout 12 s  dead-end cells 0
y2  S * * * . .
y1  . . . * . .
y0  . . . * * F
