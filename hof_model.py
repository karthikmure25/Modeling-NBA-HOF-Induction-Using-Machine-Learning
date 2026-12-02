import random
import math
import pandas as pd
import matplotlib.pyplot as plt

# loading data from the CSV into a pandas DataFrame
data = pd.read_csv("SeniorProject_Data.csv")

# columns used: name, HOF label, then the 7 features
# (Championships, MVPs, All-NBA, All-Defensive, All-Stars, Olympic/FIBA medal score, Career Production)
FEATURE_COLUMNS = [0, 1, 2, 3, 4, 5, 6, 7, 11]

# rows 0-49 are Hall of Famers, rows 50-99 are non-Hall of Famers
# picking 10 test players from each group so the test set is balanced
indexes = random.sample(range(0, 50), 10) + random.sample(range(50, 100), 10)

training_set_players = []
testing_set_players = []
losses = []

for i in range(100):
    player = list(data.iloc[i, FEATURE_COLUMNS])
    player.append(None)
    if i in indexes:
        testing_set_players.append(player)
    else:
        training_set_players.append(player)

# active players (before the 2025-26 season) that the model makes predictions for
validation_set_players = []
for i in range(101, 128):
    player = list(data.iloc[i, FEATURE_COLUMNS])
    player.append(None)
    validation_set_players.append(player)


# defining bias and weights
b = 0.0
w1 = 0.0
w2 = 0.0
w3 = 0.0
w4 = 0.0
w5 = 0.0
w6 = 0.0
w7 = 0.0

# defining hyperparameters
lr = 0.01
epochs = 100


def prediction(players):
    for i in range(len(players)):
        linear_output = (b + w1 * float(players[i][2]) + w2 * float(players[i][3]) + w3 * float(players[i][4])
                         + w4 * float(players[i][5]) + w5 * float(players[i][6]) + w6 * float(players[i][7])
                         + w7 * float(players[i][8]))
        sigmoid_output = 1 / (1 + math.exp(-linear_output))
        players[i][9] = sigmoid_output
    return players


def loss(players):
    total_loss = 0
    for player in players:
        y = int(player[1])
        y_hat = player[9]
        total_loss += -(y * math.log(y_hat + 0.00000000000001) + (1 - y) * math.log(1 - y_hat + 0.00000000000001))
    return total_loss / len(players)


def gradientdescent(players):

    global b, w1, w2, w3, w4, w5, w6, w7
    global losses

    for epoch in range(epochs):
        random.shuffle(players)
        prediction(players)

        db = 0
        dw1 = 0
        dw2 = 0
        dw3 = 0
        dw4 = 0
        dw5 = 0
        dw6 = 0
        dw7 = 0

        for player in players:
            y = int(player[1])
            y_hat = player[9]
            error = y_hat - y

            db += error
            dw1 += error * float(player[2])
            dw2 += error * float(player[3])
            dw3 += error * float(player[4])
            dw4 += error * float(player[5])
            dw5 += error * float(player[6])
            dw6 += error * float(player[7])
            dw7 += error * float(player[8])

        n = len(players)
        b -= lr * db / n
        w1 -= lr * dw1 / n
        w2 -= lr * dw2 / n
        w3 -= lr * dw3 / n
        w4 -= lr * dw4 / n
        w5 -= lr * dw5 / n
        w6 -= lr * dw6 / n
        w7 -= lr * dw7 / n

        if epoch % 20 == 0:
            print(f"Epoch {epoch}, Loss: {loss(players):.4f}")

        losses.append(loss(players))


tp = 0
tn = 0
fp = 0
fn = 0


def evaluate(players):

    global tp, tn, fp, fn

    # resetting the counts so each dataset is scored on its own
    tp = 0
    tn = 0
    fp = 0
    fn = 0

    for player in prediction(players):
        y = int(player[1])
        if player[9] >= 0.5:
            y_hat = 1
        else:
            y_hat = 0

        if y == 1 and y_hat == 1:
            tp += 1
        if y == 0 and y_hat == 0:
            tn += 1
        if y == 0 and y_hat == 1:
            fp += 1
        if y == 1 and y_hat == 0:
            fn += 1


def precision():
    return tp / (tp + fp + 1e-9)


def recall():
    return tp / (tp + fn + 1e-9)


def accuracy():
    return (tp + tn) / (tp + tn + fp + fn + 1e-9)


if __name__ == "__main__":
    gradientdescent(training_set_players)

    print("\nTraining set")
    evaluate(training_set_players)
    print("Accuracy:", accuracy())
    print("Precision:", precision())
    print("Recall:", recall())

    print("\nTest set")
    evaluate(testing_set_players)
    print("Accuracy:", accuracy())
    print("Precision:", precision())
    print("Recall:", recall())

    print("\nActive player predictions")
    for player in prediction(validation_set_players):
        print(f"{player[0]}: {player[9]:.1%}")

    print("\nBias:", b)
    for k, w in enumerate([w1, w2, w3, w4, w5, w6, w7], start=1):
        print(f"Weight {k}: {w}")

    plt.figure(figsize=(8, 5))
    plt.plot(range(len(losses)), losses, marker='o', linestyle='-')
    plt.title("Losses vs Number of Epochs")
    plt.xlabel("Number of Epochs")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.savefig("loss_curve.png", dpi=100, bbox_inches="tight")
    plt.show()
