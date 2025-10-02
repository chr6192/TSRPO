## 外部依赖
- `verl`: 
  - 来源: git@github.com:volcengine/verl.git
  - 版本: main

## 由subtree方式引入第三方RL训练框架verl

### 添加verl-origin
git remote add verl-origin git@github.com:volcengine/verl.git

### 设置main分支为subtree
git subtree add --prefix=verl verl-origin main --squash

### 更新subtree
git subtree pull --prefix=verl git@github.com:volcengine/verl.git main 
git commit -m "chore: update verl to version-xxx"