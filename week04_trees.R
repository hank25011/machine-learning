# 第 4 週：決策樹與隨機森林
# 依老師的 CART_Test.r 和 RF_Test.r 整理：
# 兩個檔案合併，加上固定亂數種子，並讓所有模型使用同一份測試資料。
# 第一次執行請先安裝：
# install.packages(c("rpart", "rpart.plot", "randomForest", "caTools", "mlbench"))

library(rpart)
library(rpart.plot)
library(randomForest)
library(caTools)
library(mlbench)

rmse <- function(pred, true) sqrt(mean((pred - true)^2))

## 一、分類：用花瓣和花萼的大小判斷鳶尾花品種 ------------------------------
data("iris")
set.seed(123)
split.iris <- sample.split(iris$Species, SplitRatio = 0.8)
train.iris <- subset(iris, split.iris == TRUE)
test.iris  <- subset(iris, split.iris == FALSE)

tree.iris <- rpart(Species ~ ., data = train.iris)
set.seed(123)
rf.iris <- randomForest(Species ~ ., data = train.iris,
                        ntree = 500, mtry = 2, importance = TRUE)

pred.tree.iris <- predict(tree.iris, test.iris, type = "class")
pred.rf.iris   <- predict(rf.iris, test.iris)

cat("\n=== 鳶尾花分類 ===\n")
cat("訓練", nrow(train.iris), "筆；測試", nrow(test.iris), "筆\n")
cat("決策樹準確率：", round(mean(pred.tree.iris == test.iris$Species), 4), "\n")
cat("隨機森林準確率：", round(mean(pred.rf.iris == test.iris$Species), 4), "\n")
cat("\n決策樹混淆矩陣\n");   print(table(Predicted = pred.tree.iris, Actual = test.iris$Species))
cat("\n隨機森林混淆矩陣\n"); print(table(Predicted = pred.rf.iris, Actual = test.iris$Species))
print(rf.iris)

png("week04_iris_tree.png", width = 1100, height = 750, res = 150)
rpart.plot(tree.iris, extra = 101)
dev.off()

## 二、迴歸：預測波士頓房價中位數（千美元）----------------------------------
data("BostonHousing", package = "mlbench")
set.seed(123)
split <- sample.split(BostonHousing$medv, SplitRatio = 0.8)
train_data <- subset(BostonHousing, split == TRUE)
test_data  <- subset(BostonHousing, split == FALSE)

lm.fit   <- glm(medv ~ ., family = gaussian(link = "identity"), data = train_data)
tree.fit <- rpart(medv ~ ., method = "anova", data = train_data)
set.seed(123)
rf.fit <- randomForest(medv ~ ., data = train_data, ntree = 500,
                       mtry = 4, nodesize = 5, importance = TRUE)

results <- data.frame(
  Model = c("Baseline (mean)", "Linear Regression", "Decision Tree", "Random Forest"),
  RMSE = c(rmse(mean(train_data$medv), test_data$medv),
           rmse(predict(lm.fit, test_data), test_data$medv),
           rmse(predict(tree.fit, test_data), test_data$medv),
           rmse(predict(rf.fit, test_data), test_data$medv)))
cat("\n=== 波士頓房價 ===\n")
cat("訓練", nrow(train_data), "筆；測試", nrow(test_data), "筆\n")
print(results, digits = 4)
cat("\n隨機森林變數重要性\n")
print(round(importance(rf.fit)[order(-importance(rf.fit)[, 1]), ], 2))

png("week04_boston_importance.png", width = 1100, height = 750, res = 150)
varImpPlot(rf.fit, type = 1, main = "Variable Importance: Boston Housing")
dev.off()

png("week04_boston_pred.png", width = 1500, height = 560, res = 150)
par(mfrow = c(1, 3), mar = c(4, 4, 2.5, 1))
preds <- list("Linear Regression" = predict(lm.fit, test_data),
              "Decision Tree" = predict(tree.fit, test_data),
              "Random Forest" = predict(rf.fit, test_data))
for (nm in names(preds)) {
  plot(preds[[nm]], test_data$medv, xlim = c(0, 50), ylim = c(0, 50), pch = 19,
       col = "#1d4e8999", xlab = "Predicted", ylab = "Observed", main = nm)
  abline(0, 1, col = "red", lty = 2)
}
dev.off()
