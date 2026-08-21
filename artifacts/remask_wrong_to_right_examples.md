# Remask 錯改對案例整理

整理日期：2026-06-02

## 對照來源

### GSM8K

- Baseline:
  [gsm8k.json](/work/leotsia0416/projects/SDAR/evaluation/opencompass/outputs/eval-chat-sdar-gap-training_157757-hf-noremask-all/training_157757/checkpoint-375/20260407_215018/results/checkpoint-375-gap-b4-thr0_95-rt1_00-t0_00-rs0_00-ri1-rw5-rstk192-pg192-tg1/gsm8k.json)
- Recent remask:
  [gsm8k.json](/work/leotsia0416/projects/SDAR/evaluation/opencompass/outputs/gsm8k_ckpt375_strict_rt085_st128_bs2_20260601/20260601_173705/results/checkpoint-375-gap-b4-thr0_95-rt0_85-t0_00-rs0_00-ri2-rw3-rstk128-pg128-tg1/gsm8k.json)
- Remask trace:
  [remask_trace.jsonl](/work/leotsia0416/projects/SDAR/evaluation/opencompass/outputs/gsm8k_ckpt375_strict_rt085_st128_bs2_20260601/20260601_173705/summary/remask_trace.jsonl)

整體結果：

- `wrong -> right`: 71 題
- `right -> wrong`: 77 題

### HumanEval

- Baseline:
  [openai_humaneval.json](/work/leotsia0416/projects/SDAR/evaluation/opencompass/outputs/humaneval_gap_ckpt440_noremask_20260531/20260531_172058/results/checkpoint-440-gap-code-b4-thr0_95-rt1_00-t0_00-rs0_00-ri1-rw5-rstk192-pg192-tg1/openai_humaneval.json)
- Recent remask:
  [openai_humaneval.json](/work/leotsia0416/projects/SDAR/evaluation/opencompass/outputs/humaneval_gap_ckpt440_rt029_st192_20260531/20260531_165316/results/checkpoint-440-gap-code-b4-thr0_95-rt0_29-t0_00-rs0_00-ri1-rw5-rstk192-pg192-tg1/openai_humaneval.json)
- Strict baseline:
  [openai_humaneval.json](/work/leotsia0416/projects/SDAR/evaluation/opencompass/outputs/humaneval_gap_ckpt440_strict_noremask_20260531/20260531_181921/results/checkpoint-440-gap-code-b4-thr0_95-rt1_00-t0_00-rs0_00-ri1-rw5-rstk192-pg192-tg1/openai_humaneval.json)
- Strict remask:
  [openai_humaneval.json](/work/leotsia0416/projects/SDAR/evaluation/opencompass/outputs/humaneval_gap_ckpt440_strict_rt029_20260531/20260531_183943/results/checkpoint-440-gap-code-b4-thr0_95-rt0_29-t0_00-rs0_00-ri1-rw5-rstk192-pg192-tg1/openai_humaneval.json)

整體結果：

- 非 strict 配對 `wrong -> right`: 4 題
- 非 strict 配對 `right -> wrong`: 2 題
- strict 配對 `wrong -> right`: 0 題
- strict 配對 `right -> wrong`: 0 題

## GSM8K 代表案例

### gsm8k_test_975

題目：

> Richard, Jerry, and Robert are going to share 60 cherries. If Robert has 30 cherries, and has 10 more than Richard, how many more cherries does Robert have than Jerry?

- baseline 預測：`10`
- remask 預測：`20`
- 正解：`20`
- remask 統計：`steps_with_remask = 40`, `total_remasked_tokens = 75`

路徑差異：

- baseline 先算出 Richard = 20，接著把 Jerry 錯當成 `60 - 20 = 40` 後，直接比較 `40 - 30`，輸出 `10`。
- remask 版本中途也碰到 `30 - 40 = -10` 的錯方向，但最後答案翻成 `20`，顯示 reroll 後終端解路徑有改變。

完整輸出（重點差異已粗體）：

Baseline:

> To solve this problem, we need to determine how many cherries Richard and Jerry have, and then compare how many cherries Robert has to Jerry's share.
>
> 1. **Determine the number of cherries Richard has:**
>    Since Robert has 30 cherries and has 10 more than Richard, we can calculate the number of cherries Richard has by subtracting 10 from Robert's share:
>    $$
>    \text{Richard's cherries} = 30 - 10 = 20
>    $$
>
> 2. **Calculate the total number of cherries Richard and Jerry have:**
>    We know the total number of cherries is 60. If Richard has 20 cherries, then the number of cherries Jerry has is:
>    $$
>    \text{Jerry's cherries} = 60 - 20 = 40
>    $$
>
> 3. **Determine how many more cherries Robert has than Jerry:**
>    Robert has 30 cherries, and Jerry has 40 cherries. The difference in the number of cherries between Robert and Jerry is:
>    $$
>    \text{Difference} = **40 - 30 = 10**
>    $$
>
> Therefore, Robert has $\boxed{10}$ more cherries than Jerry.

Remask:

> To solve this problem, we need to determine how many cherries Richard and Jerry have, and then compare how many cherries Robert has to Jerry's share.
>
> 1. **Determine the number of cherries Richard has:**
>    Since Robert has 30 cherries and has 10 more than Richard, we can calculate the number of cherries Richard has as follows:
>    $$
>    \text{Richard's cherries} = \text{Robert's cherries} - 10 = 30 - 10 = 20
>    $$
>
> 2. **Calculate the total number of cherries Richard and Jerry have together:**
>    Adding total number of cherries that Richard and Jerry have together is:
>    $$
>    \text{Richard's cherries} + \text{Jerry's cherries} = 20 + \text{Jerry's cherries}
>    $$
>
> 3. **Determine the number of cherries Jerry has:**
>    Since the total number of cherries is 60, and we know Richard has 20 cherries, we can find Jerry's share by subtracting Richard's share from the total:
>    $$
>    \text{Jerry's cherries} = 60 - \text{Richard's cherries} = 60 - 20 = 40
>    $$
>
> 4. **Calculate how many more cherries Robert has than Jerry:**
>    Subtracting Jerry's share, Robert's share gives us:
>    $$
>    \text{Robert's cherries} - \text{Jerry's cherries} = **30 - 40 = -10**
>    $$
>
> However, this result seems incorrect because it implies Robert has fewer cherries than Jerry, which contradicts the problem statement. Let's re-evaluate the problem:
>
> Given that Robert has 30 cherries and has 10 more than Richard, and the total cherries are 60, we should correctly distribute the cherries as follows:
>
> - Robert has 30 cherries.
> - Richard has 20 cherries (since Robert has 10 more than Richard).
> - Jerry has **10** cherries (since the total cherries are 60, and Richard and Jerry together have 30 cherries).
>
> Now, let's calculate how many more cherries Robert has than Jerry:
> $$
> \text{Robert's cherries} - \text{Jerry's cherries} = **30 - 10 = 20**
> $$
>
> Thus, Robert has $\boxed{20}$ more cherries than Jerry.

### gsm8k_test_1068

題目：

> One meatball sub sandwich contains 4 meatballs. Sidney ordered 3 less than ten meatball sub sandwiches. Then Mark ate 4 of Sidney's meatball sub sandwiches. So Sidney ordered another three sub sandwiches. How many meatballs were in the sub sandwiches that remained?

- baseline 預測：`6`
- remask 預測：`24`
- 正解：`24`
- remask 統計：`steps_with_remask = 18`, `total_remasked_tokens = 70`

路徑差異：

- baseline 只追蹤「剩幾個 sandwiches」，算成 `7 - 4 + 3 = 6`，沒有把問題轉回 meatballs。
- remask 版本改成完整換算：初始 `7 * 4 = 28`、被吃掉 `4 * 4 = 16`、再補 `3 * 4 = 12`，最後得到 `28 - 16 + 12 = 24`。

完整輸出（重點差異已粗體）：

Baseline:

> First, let's calculate how many meatball sub sandwiches Sidney initially ordered. Sidney ordered 3 less than ten meatball sub sandwiches, so he ordered $10 - 3 = 7$ meatball sub sandwiches.
>
> Then, Mark ate 4 of Sidney's meatball sub sandwiches, so the number of meatball sub sandwiches that remained is **$7 - 4 = 3$**.
>
> Finally, Sidney ordered another three meatball sub sandwiches, so the total number of meatball sub sandwiches that remained is **$3 + 3 = 6$**.
>
> Therefore, the final answer is $\boxed{6}$.

Remask:

> To solve this problem, let's break it down into steps and calculate the number of meatballs remaining at each stage.
>
> 1. **Initial Order**: Sidney ordered 3 less than ten meatball sub sandwiches. This means Sidney ordered $10 - 3 = 7$ meatball sub sandwiches. Since each sandwich contains 4 meatballs, the total number of meatballs Sidney ordered is **$7 \times 4 = 28$**.
>
> 2. **Mark's Consumption**: Mark ate 4 of Sidney's meatball sub sandwiches. Since each sandwich contains 4 meatballs, Mark ate **$4 \times 4 = 16$** meatballs.
>
> 3. **Sidney's Second Order**: Sidney ordered another three sub sandwiches. This means Sidney ordered **$3 \times 4 = 12$** meatballs.
>
> 4. **Total Meatballs Ordered**: Adding the initial number of meatballs Sidney ordered and the additional number of meatballs she ordered, we, we get **$28 + 12 = 40$** meatballs in total.
>
> 5. **Meatballs Eaten by Mark**: Mark ate 16 meatballs.
>
> 6. **Meatballs Remaining**: Subtracting the meatballs eaten by Mark from the total number of meatballs, we get **$40 - 16 = 24$** meatballs remaining.
>
> Therefore, the number of meatballs in the sub sandwiches that remained is $\boxed{24}$.

### gsm8k_test_325

題目：

> Jaime is a computer programmer for a company that currently has employed 100 people. Senior programmers are paid $400 more than junior programmers. If the number of Junior programmers is 2/5 of the total number of employees, and they are each paid $2000 per month, calculate the total amount of money the company pays to all the programmers per month.

- baseline 預測：`160400`
- remask 預測：`224000`
- 正解：`224000`
- remask 統計：`steps_with_remask = 16`, `total_remasked_tokens = 49`

路徑差異：

- baseline 算出 junior 總薪 `80000` 後，把 senior 總薪錯寫成 `80000 + 400 = 80400`。
- remask 版本改成先算 senior 單人薪資 `2400`，再乘 senior 人數 `60 * 2400 = 144000`，最後總和 `80000 + 144000 = 224000`。

完整輸出（重點差異已粗體）：

Baseline:

> To solve this problem, we need to calculate the total amount of money the company pays to all the programmers per month. We are given the following information:
>
> 1. The company currently has employed 100 people.
> 2. The number of Junior programmers is 2/5 of the total number of employees.
> 3. Junior programmers are paid $2000 per month.
> 4. Senior programmers are paid $400 more than Junior programmers.
>
> First, let's calculate the number of Junior programmers:
>
> $$ \text{Number of Junior programmers} = \frac{2}{5} \times 100 = 40 $$
>
> Next, we calculate the number of Senior programmers:
>
> $$ \text{Number of Senior programmers} = 100 - 40 = 60 $$
>
> Now, we calculate the monthly payment to the Junior programmers:
>
> $$ \text{Monthly payment to Junior programmers} = 40 \times 2000 = 80000 $$
>
> Then, we calculate the monthly payment to the Senior programmers:
>
> $$ \text{Monthly payment to Senior programmers} = **80000 + 400 = 80400** $$
>
> Finally, we calculate the total amount of money the company pays to all the programmers per month:
>
> $$ \text{Total monthly payment} = **80000 + 80400 = 160400** $$
>
> Therefore, the total amount of money the company pays to all the programmers per month is $\boxed{160400}$.

Remask:

> To solve this problem, we need to calculate the total amount of money the company pays to all the programmers per month. We are given that the company currently has employed 100 people, and the number of junior programmers is 2/5 of the total number of employees. Senior programmers are paid $400 more than junior programmers, who are each paid $2000 per month.
>
> First, let's calculate the number of junior programmers:
> $$ \text{Number of junior programmers} = \frac{2}{5} \times 100 = 40 $$
>
> Next, we calculate the number of senior programmers:
> $$ \text{Number of senior programmers} = 100 - 40 = 60 $$
>
> Now, we calculate the total amount of money the company pays to the junior programmers per month:
> $$ \text{Total payment to junior programmers} = 40 \times 2000 = 80,000 $$
>
> Then, we calculate the total amount of money the company pays to the senior programmers per month:
> $$ \text{Total payment to senior programmers} = **60 \times (2000 + 400) = 60 \times 2400 = 144,000** $$
>
> Finally, we calculate the total amount of money the company pays to all the programmers per month:
> $$ \text{Total payment to all programmers} = **80,000 + 144,000 = 224,000** $$
>
> Therefore, the total amount of money the company pays to all the programmers per month is $\boxed{224,000}$.

## HumanEval 錯改對案例

### HumanEval/10

- baseline：`failed: unsupported operand type(s) for +: 'bool' and 'str'`
- remask：`passed`

路徑差異：

- baseline 直接把 `is_palindrome(prefix)` 的布林值和字串相加，函式結構本身就壞掉。
- remask 改成正常做法：先檢查整串是否已是 palindrome，否則枚舉 suffix，找到最短補尾方案。

完整輸出（重點差異已粗體）：

Baseline:

> def make_palindrome(string: str) -> str:
>     """ Find the shortest palindrome that begins with a supplied string.
>     Algorithm idea is simple:
>     - Find the longest postfix of supplied string that is a palindrome.
>     - Append to the end of the string reverse of a string prefix that comes before the palindromic suffix.
>     >>> is_palindrome('')
>     True
>     >>> is_palindrome('cat')
>     False
>     >>> is_palindrome('cata')
>     True
>     """
>     postfix = is_palindrome(string)
>     if postfix:
>         return string
>     else:
>         prefix = string[:-1]
>         return **is_palindrome(prefix) + string**

Remask:

> def make_palindrome(string: str) -> str:
>     """ Find the shortest palindrome that begins with a supplied string.
>     Algorithm idea is simple:
>     - Find the longest postfix of supplied string that is a palindrome.
>     - Append to the end of the string reverse of a string prefix that comes before the palindromic suffix.
>     >>> is_palindrome('')
>     True
>     >>> is_palindrome('cat')
>     False
>     >>> is_palindrome('cata')
>     True
>     """
>
>     if **is_palindrome(string)**:
>         return string
>
>     for i in range(len(string)):
>         if **is_palindrome(string[i:])**:
>             return **string + string[:i][::-1]**
>
>     return string + string[::-1]

### HumanEval/62

- baseline：`failed: list index out of range`
- remask：`passed`

路徑差異：

- baseline 用遞迴與 `xs[1]`，對短輸入不安全。
- remask 改成標準導數形式：`[i * xs[i] for i in range(1, len(xs))]`。

完整輸出（重點差異已粗體）：

Baseline:

> def derivative(xs: list) -> list:
>     if xs == []:
>         return []
>     else:
>         return **[xs[1]] + derivative([xs[i+1] for i in range(len(xs)-1)])**

Remask:

> def derivative(xs: list):
>     """ xs represent coefficients of a polynomial.
>     xs[0] + xs[1] * x + xs[2] * x^2 + ....
>      Return derivative of this polynomial in the same form.
>     >>> derivative([3, 1, 2, 4, 5])
>     [1, 4, 12, 20]
>     >>> derivative([1, 2, 3])
>     [2, 6]
>     """
>     return **[i * xs[i] for i in range(1, len(xs))]**

額外 trace：

- 專門 probe 目錄：
  [remask_trace.jsonl](/work/leotsia0416/projects/SDAR/evaluation/opencompass/outputs/humaneval_case62_strict_rt029_probe_20260531/20260531_200733/summary/remask_trace.jsonl)

### HumanEval/86

- baseline：`failed: sequence item 0: expected str instance, list found`
- remask：`passed`

路徑差異：

- baseline 寫成 `''.join(sorted(word) for word in words)`，把 list 直接送進最外層 `join`。
- remask 改成先對每個單字做 `"".join(sorted(word))`，再用空白把單字串回去。

完整輸出（重點差異已粗體）：

Baseline:

> def anti_shuffle(s):
>     words = s.split()
>     ordered_words = **''.join(sorted(word) for word in words)**
>     return ordered_words

Remask:

> def anti_shuffle(s):
>     words = s.split()
>     ordered_words = **["".join(sorted(word)) for word in words]**
>     return **" ".join(ordered_words)**

### HumanEval/105

- baseline：`failed: Error`
- remask：`passed`

路徑差異：

- baseline 用 `names[x]` 做索引，對數字名稱映射有 off-by-one 問題。
- remask 版本先過濾 `1..9`，再用 `names[int(i) - 1]` 取名稱，路徑回到正確索引。

完整輸出（重點差異已粗體）：

Baseline:

> def by_length(arr):
>     """
>     Given an array of integers, sort the integers that are between 1 and 9 inclusive,
>     reverse the resulting array, and then replace each digit by its corresponding name from
>     "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine".
>
>     For example:
>       arr = [2, 1, 1, 4, 5, 8, 2, 3]
>             -> sort arr -> [1, 1, 2, 2, 3, 4, 5, 8]
>             -> reverse arr -> [8, 5, 4, 3, 2, 2, 1, 1]
>       return ["Eight", "Five", "Four", "Three", "Two", "Two", "One", "One"]
>
>       If the array is empty, return an empty array:
>       arr = []
>       return []
>
>       If the array has any strange number ignore it:
>       arr = [1, -1 , 55]
>             -> sort arr -> [-1, 1, 55]
>             -> reverse arr -> [55, 1, -1]
>       return = ['One']
>     """
>     names = ["One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]
>     sorted_arr = sorted([x for x in arr if 1 <= x <= 9])
>     reversed_arr = sorted_arr[::-1]
>     return **[names[x] for x in reversed_arr]**

Remask:

> def by_length(arr):
>     """
>     Given an array of integers, sort the integers that are between 1 and 9 inclusive,
>     reverse the resulting array, and then replace each digit by its corresponding name from
>     "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine".
>
>     For example:
>       arr = [2, 1, 1, 4, 5, 8, 2, 3]
>             -> sort arr -> [1, 1, 2, 2, 3, 4, 5, 8]
>             -> reverse arr -> [8, 5, 4, 3, 2, 2, 1, 1]
>       return ["Eight", "Five", "Four", "Three", "Two", "Two", "One", "One"]
>
>       If the array is empty, return an empty array:
>       arr = []
>       return []
>
>       If the array has any strange number ignore it:
>       arr = [1, -1 , 55]
>             -> sort arr -> [-1, 1, 55]
>             -> reverse arr -> [55, 1, -1]
>       return = ['One']
>     """
>     names = ["One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]
>     arr = **[str(i) for i in arr if 1 <= i <= 9]**
>     arr.sort()
>     arr.reverse()
>     return **[names[int(i) - 1] for i in arr]**

## 可直接追的重點

- `gsm8k` 最近這批確實有不少 `wrong -> right`，但同時也有差不多量級的 `right -> wrong`，所以比較像「推理路徑被重寫」，不只是單向提升。
- `HumanEval` 最近最乾淨的 `wrong -> right` 在非 strict 配對，共 4 題；strict 配對沒有出現 `wrong -> right`。
- 如果要繼續往下看，最值得先展開的是：
  `gsm8k_test_975`, `gsm8k_test_1068`, `gsm8k_test_325`, `HumanEval/62`
