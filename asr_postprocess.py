"""
ASR 后处理器 - 翻译项目专用简化版
参考 wanglaosan 项目的三层校正：
1. 词频校正（FreqCorrector.correct）
2. 词库验证（DictValidator.validate_text）
3. （可选）SCAC 话题校正（TopicTagger.correct_asr）

本模块只实现前两层，第三层可选。
"""
import os, json, re, jieba
from pypinyin import pinyin, Style


# ============================================================
# 1. 词频校正器（输入法逻辑）
# ============================================================
# 高频同音字替换表（拼音 → 按频率降序排列的常用字）
# 来源：wanglaosan 项目 freq_corrector.py FREQ_TABLE
FREQ_TABLE = {
    "xiao": ["小", "笑", "校", "效", "消", "销", "萧", "肖", "晓", "孝", "宵", "哮", "啸", "硝", "霄", "淆"],
    "da": ["大", "打", "达", "答", "搭", "瘩"],
    "shi": ["是", "时", "事", "十", "实", "使", "世", "市", "式", "始", "示", "士", "试", "史", "识", "失", "石", "势", "适", "施", "师", "食", "释", "室", "视"],
    "de": ["的", "得", "地", "德"],
    "yi": ["一", "以", "已", "也", "意", "因", "义", "易", "依", "议", "亿", "移", "益", "异", "衣", "宜", "艺", "忆", "译", "抑", "疑", "遗"],
    "ji": ["几", "机", "级", "即", "及", "己", "既", "记", "技", "计", "基", "集", "极", "积", "际", "继", "纪", "击", "急", "寄", "季", "济", "吉", "鸡"],
    "li": ["里", "力", "理", "利", "立", "例", "离", "历", "李", "丽", "礼", "厉", "粒", "励", "梨", "莉", "黎"],
    "zhi": ["只", "之", "知", "直", "至", "值", "制", "指", "质", "志", "治", "支", "职", "止", "纸", "植", "置", "致"],
    "you": ["有", "又", "由", "右", "油", "游", "友", "优", "犹", "幽", "悠", "邮", "尤", "铀"],
    "zai": ["在", "再", "载", "栽", "灾", "宰", "哉"],
    "bu": ["不", "部", "步", "布", "补", "捕", "卜", "簿"],
    "ren": ["人", "认", "任", "忍", "仁", "韧", "刃"],
    "shang": ["上", "商", "伤", "赏", "尚"],
    "xia": ["下", "夏", "吓", "虾", "侠", "瞎", "霞", "暇"],
    "guo": ["过", "国", "果", "锅", "裹", "郭"],
    "he": ["和", "何", "合", "河", "喝", "核", "贺", "荷", "鹤", "盒"],
    "jia": ["家", "加", "假", "价", "嘉", "甲", "驾", "架", "佳", "夹"],
    "kan": ["看", "刊", "砍", "堪", "勘", "坎"],
    "xiang": ["想", "向", "像", "响", "相", "乡", "香", "箱", "详", "享", "项", "巷"],
    "ting": ["听", "停", "挺", "庭", "厅", "亭", "廷"],
    "shuo": ["说", "硕", "朔", "烁"],
    "dui": ["对", "队", "堆", "兑"],
    "chang": ["长", "常", "场", "唱", "厂", "尝", "偿", "畅", "肠", "昌", "猖", "敞"],
    "qing": ["请", "情", "清", "轻", "青", "庆", "晴", "倾"],
    "rang": ["让", "嚷", "壤"],
    "gei": ["给"],
    "bie": ["别", "憋", "瘪", "鳖"],
    "sheng": ["生", "声", "省", "胜", "升", "盛", "圣", "剩", "绳", "牲"],
    "jing": ["经", "精", "京", "景", "静", "净", "镜", "竞", "境", "惊", "敬", "警", "井", "晶", "径", "茎"],
    "dong": ["动", "东", "懂", "冬", "冻", "洞", "栋", "董"],
    "ming": ["明", "名", "命", "鸣", "铭", "冥"],
    "hua": ["话", "化", "花", "画", "华", "划", "滑", "哗"],
    "cheng": ["成", "城", "程", "称", "承", "乘", "撑", "诚", "秤", "澄", "橙"],
    "gong": ["工", "公", "共", "功", "供", "攻", "宫", "恭", "弓", "巩", "贡"],
    "zhong": ["中", "种", "重", "众", "终", "钟", "忠", "衷", "肿", "仲"],
    "tong": ["同", "通", "统", "痛", "铜", "童", "桶", "捅"],
    "neng": ["能"],
    "yao": ["要", "也", "药", "遥", "摇", "咬", "腰", "邀", "妖", "窑", "耀"],
    "mei": ["没", "每", "美", "妹", "梅", "煤", "眉", "媒", "枚", "霉", "玫"],
    "wen": ["问", "文", "闻", "温", "稳", "纹", "吻", "蚊"],
    "yong": ["用", "永", "勇", "拥", "涌", "踊", "佣", "庸", "雍"],
    "kai": ["开", "凯", "慨", "楷"],
    "zou": ["走", "奏", "揍", "邹"],
    "liang": ["两", "亮", "量", "良", "凉", "粮", "梁", "辆"],
    "wan": ["万", "完", "晚", "玩", "碗", "弯", "湾", "丸", "挽", "惋", "婉"],
    "hao": ["好", "号", "毫", "豪", "耗", "浩", "壕"],
    "dao": ["到", "道", "倒", "刀", "导", "岛", "盗", "稻", "悼"],
    "zhao": ["找", "着", "照", "招", "朝", "罩", "兆", "赵", "沼", "召"],
    "zuo": ["做", "作", "坐", "座", "左", "昨"],
    "pian": ["片", "篇", "偏", "骗", "便"],
    "dian": ["点", "电", "店", "典", "垫", "淀", "殿", "奠", "碘", "滇"],
    "fang": ["方", "放", "房", "防", "访", "仿", "纺", "芳", "坊"],
    "tian": ["天", "田", "添", "甜", "填", "舔"],
    "gan": ["干", "感", "敢", "赶", "甘", "肝", "竿", "杆", "橄"],
    "qian": ["前", "钱", "千", "签", "浅", "潜", "迁", "铅", "谦", "欠", "歉", "嵌"],
    "le": ["了", "乐", "勒"],
    "ma": ["吗", "妈", "马", "骂", "麻", "码", "蚂", "嘛"],
    "ba": ["吧", "把", "八", "爸", "拔", "罢", "坝", "芭", "疤", "霸"],
    "ne": ["呢", "呢"],
    "na": ["那", "拿", "哪", "呐", "纳", "娜"],
    "ta": ["他", "她", "它", "踏", "塔", "塌", "拓"],
    "wo": ["我", "握", "窝", "沃", "卧"],
    "ni": ["你", "泥", "逆", "拟", "匿", "腻"],
    "men": ["们", "门", "闷", "焖"],
    "lai": ["来", "赖", "莱", "睐"],
    "qu": ["去", "取", "区", "趣", "曲", "渠", "驱", "屈", "娶"],
    "chi": ["吃", "持", "迟", "尺", "池", "齿", "翅", "耻", "斥", "赤"],
    "dang": ["当", "党", "挡", "档", "荡", "铛"],
    "hou": ["后", "候", "厚", "猴", "吼", "侯", "喉"],
    "bei": ["被", "北", "背", "备", "杯", "倍", "悲", "辈", "碑", "贝"],
    "lao": ["老", "劳", "牢", "捞", "姥", "佬", "涝"],
    "gui": ["贵", "归", "鬼", "规", "桂", "柜", "轨", "闺", "瑰", "硅", "龟"],
    "sui": ["岁", "随", "虽", "碎", "穗", "遂", "隋"],
    "mian": ["面", "免", "棉", "眠", "绵", "勉", "缅"],
    "nian": ["年", "念", "粘", "捻", "撵"],
    "ke": ["可", "课", "克", "客", "科", "刻", "颗", "棵", "壳", "渴", "磕"],
    "jiu": ["就", "九", "酒", "久", "旧", "救", "究", "纠", "舅"],
    "cai": ["才", "菜", "采", "彩", "材", "财", "裁", "猜", "踩", "蔡"],
    "xin": ["新", "心", "信", "辛", "欣", "薪", "芯", "锌"],
    "suan": ["算", "酸", "蒜"],
    "zhen": ["真", "针", "阵", "镇", "振", "震", "珍", "诊", "枕", "斟", "甄", "贞"],
    "lian": ["连", "脸", "练", "联", "链", "恋", "莲", "帘", "怜", "炼", "敛", "廉"],
    "pao": ["跑", "炮", "泡", "抛", "袍", "刨"],
    "du": ["都", "度", "读", "独", "毒", "堵", "赌", "肚", "杜", "渡"],
    "pi": ["批", "皮", "片", "屁", "匹", "劈", "疲", "脾", "啤", "僻", "譬"],
    "luo": ["落", "罗", "络", "逻", "螺", "裸", "骡", "锣"],
    "hun": ["混", "婚", "魂", "浑", "昏", "荤"],
    "jian": ["见", "件", "建", "间", "简", "剑", "检", "健", "坚", "减", "渐", "践", "肩", "监", "兼", "鉴", "尖", "箭", "荐"],
    "shan": ["山", "善", "闪", "扇", "珊", "杉", "删", "衫", "擅"],
    "fan": ["反", "翻", "饭", "犯", "番", "烦", "范", "繁", "泛", "帆", "凡", "贩"],
    "shu": ["书", "数", "树", "输", "属", "术", "述", "鼠", "束", "熟", "竖", "梳", "舒", "叔", "殊", "蔬", "薯"],
    "zhuan": ["转", "专", "赚", "砖", "传", "撰", "篆"],
    "yuan": ["远", "原", "员", "元", "院", "园", "源", "圆", "愿", "缘", "援", "怨", "冤"],
    "xue": ["学", "雪", "血", "穴", "靴", "薛"],
    "ban": ["半", "办", "班", "般", "版", "板", "扮", "拌", "伴", "搬", "瓣"],
    "er": ["二", "耳", "而", "尔", "儿"],
    "gu": ["古", "故", "顾", "骨", "鼓", "谷", "股", "固", "估", "孤", "姑", "辜"],
    "qiu": ["球", "求", "秋", "丘", "囚", "酋", "泅"],
    "zheng": ["正", "整", "政", "争", "证", "征", "蒸", "症", "郑", "挣"],
    "ying": ["应", "影", "英", "营", "赢", "迎", "映", "硬", "樱", "盈", "蝇", "鹰", "婴"],
    "shou": ["手", "收", "受", "首", "守", "授", "瘦", "售", "寿", "兽"],
    "lu": ["路", "录", "露", "陆", "鹿", "炉", "卤", "鲁", "芦", "庐", "颅", "碌"],
    "mang": ["忙", "盲", "茫", "芒", "莽"],
}

# 常用词组保护列表（来源：wanglaosan freq_corrector.py PROTECTED）
PROTECTED_PHRASES = [
    "孝顺", "孝敬", "孝子", "孝心", "尽孝",
    "效果", "效率", "有效", "效益", "生效",
    "校园", "学校", "校长",
    "事情", "时间", "时候", "实在", "实际", "世界", "市场", "城市",
    "开始", "历史", "认识", "知识", "方式", "形式", "模式", "试试",
    "食物", "食品", "粮食", "石头", "钻石", "老师", "律师", "医师",
    "适合", "合适", "施工", "设施", "释放", "解释", "视频", "电视",
    "意思", "意见", "注意", "同意", "愿意", "满意", "意义", "意识",
    "一定", "一样", "一起", "一直", "一般", "一切", "一些",
    "已经", "因为", "以为", "以前", "以后", "以及", "可以",
    "容易", "交易", "贸易", "便宜", "记忆", "回忆", "翻译",
    "移动", "转移", "差异", "异常", "遗憾", "遗留", "怀疑",
    "机会", "机器", "手机", "飞机", "机场", "机关", "危机",
    "级别", "年级", "阶级", "即使", "立即", "即刻",
    "记住", "记得", "记录", "忘记", "日记", "笔记",
    "技术", "科技", "计划", "计算", "设计", "统计",
    "基本", "基础", "根基", "积极", "积累", "集中", "收集",
    "纪念", "纪律", "世纪", "击败", "攻击", "急忙", "着急",
    "鸡蛋", "鸡肉", "母鸡", "公鸡",
    "里面", "这里", "那里", "哪里", "心里",
    "力量", "能力", "努力", "实力", "权力", "压力", "动力",
    "道理", "管理", "处理", "心理", "合理", "理由", "理解",
    "利益", "利用", "胜利", "顺利", "便利", "锋利", "有利",
    "成立", "独立", "建立", "站立",
    "例子", "举例", "案例", "例如",
    "离开", "距离", "分离",
    "历史", "经历", "日历",
    "李子", "桃李",
    "美丽", "华丽", "壮丽", "秀丽",
    "礼物", "礼貌", "送礼", "婚礼",
    "只是", "只有", "只能", "只好", "不只",
    "知道", "知识", "通知", "无知",
    "直接", "一直", "直到", "正直",
    "至少", "至今", "甚至", "以至",
    "值得", "价值", "数值",
    "制度", "控制", "制作", "制造", "限制",
    "指出", "指导", "指挥", "指标", "手指",
    "质量", "本质", "物质", "品质", "性质",
    "志愿", "意志", "杂志",
    "治疗", "政治", "统治",
    "支持", "支付", "支撑", "支出",
    "职业", "职务", "职位", "辞职",
    "动作", "运动", "活动", "移动", "劳动", "自动", "感动", "行动",
    "东西", "东方", "东北", "东南",
    "懂得", "懂事",
    "冬天", "冬季", "寒冬",
    "冻结", "冷冻", "解冻",
    "洞口", "山洞", "漏洞",
    "明白", "明天", "明显", "光明", "聪明", "说明", "证明", "表明",
    "名字", "名称", "有名", "著名", "出名", "姓名",
    "命运", "生命", "性命", "寿命", "革命",
    "说话", "电话", "讲话", "废话", "神话", "笑话",
    "变化", "文化", "化学", "进化", "消化", "强化", "简化",
    "花园", "花费", "鲜花", "开花",
    "计划", "规划", "策划",
    "画画", "画家", "油画", "漫画",
    "中华", "华人", "华丽",
    "滑冰", "光滑", "滑稽", "润滑",
    "中间", "中国", "中心", "中央", "中午", "其中", "集中",
    "种类", "品种", "种子", "种植",
    "重要", "重大", "重点", "重新", "重复", "严重", "尊重",
    "群众", "观众", "听众", "公众",
    "最终", "终于", "始终",
    "钟头", "时钟", "闹钟",
    "忠诚", "忠实",
    "书本", "读书", "图书",
    "数学", "数字", "数量", "数据",
    "大树", "种树", "树木", "树林",
    "输入", "输出", "运输", "传输",
    "属于", "金属",
    "技术", "艺术", "武术", "学术",
    "叙述", "描述", "讲述",
    "老鼠", "松鼠",
    "束缚", "结束", "约束",
    "熟悉", "成熟", "熟练",
    "梳子", "梳头",
    "舒服", "舒适",
    "叔叔",
    "特殊", "殊荣",
    "蔬菜",
    "红薯", "地瓜",
    "不知道", "怎么办", "为什么", "怎么样", "没关系", "对不起",
    "来不及", "了不起", "差不多", "好不好", "行不行", "要不要",
    "想不到", "受不了", "看不见", "听不到", "说不定", "忍不住",
    "做不到", "赶不上", "吃不消", "合不来", "过不去", "回不去",
    "靠不住", "看不起", "用不着", "舍不得", "说不出", "坐不住",
    "计算机", "电视机", "洗衣机", "打印机", "手机壳",
    "图书馆", "博物馆", "体育馆", "展览馆",
    "幼儿园", "动物园", "植物园", "公园里",
    "幼儿园", "动物园", "植物园", "公园里",
    "办公室", "教室里", "实验室", "会议室",
    "自行车", "公交车", "出租车", "火车站",
    "飞机场", "停车场", "运动场",
    "电影院", "医院里", "学院里",
    "一辈子", "一家子", "一下子", "老头子", "老婆子",
    "男孩子", "女孩子", "小孩子",
    "星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期天",
    "老百姓", "年轻人", "负责人", "当事人",
    "普通话", "广东话", "北京话",
    "看一下", "试一下", "等一下", "想一下", "问一下", "查一下",
    "看一看", "想一想", "试一试", "问一问", "走一走", "说一说",
    "听一听", "闻一闻", "摸一摸", "尝一尝", "数一数",
    # ── 会议/办公场景高频词组（由实机测试发现过度纠正后补充）──
    "发布", "销售", "功能", "优化", "继续", "五十", "十五",
    "数据", "调整", "反馈", "积极", "预算", "推广",
    "性能", "完成", "申请", "讨论", "产品", "计划",
    "增长", "需要", "方面", "下次", "会议", "跟进",
    "配置", "搭建", "上线", "搭建", "测试", "修复",
    "开发", "安全", "审计", "漏洞", "推送", "通知",
    "版本", "公测", "内测", "上线", "迭代", "团队",
    "项目", "进度", "通过", "审批", "里程碑",
    "提议", "建议", "异议", "审议", "协议", "同意", "注意", "意义",
    "架构", "升级", "配置", "部署", "监控",
]

# 极少量稳定错例：必须扎根于词库/组词，禁止扩成开放式语义后处理。
KNOWN_PHRASE_FIXES = {
    "提一": "提议",
    "建一": "建议",
    "会一": "会议",
    "注一": "注意",
    "同一": "同意",
}


class FreqCorrector:
    """基于词频的同音字校正器（简化版，只做词频校正）"""
    
    def __init__(self):
        # 构建 字→(拼音, 频率排名) 映射
        self._char_rank = {}  # char → rank (越小越常用)
        for py, chars in FREQ_TABLE.items():
            for rank, char in enumerate(chars):
                if char not in self._char_rank or rank < self._char_rank[char][1]:
                    self._char_rank[char] = (py, rank)
        
        # 构建 拼音→最常用字 映射
        self._py_best = {}
        for py, chars in FREQ_TABLE.items():
            self._py_best[py] = chars  # 已按频率排序
    
    def correct(self, text, top_n=8):
        """
        校正文本中的低频同音字
        只替换：该字在频率表中排名靠后，且存在更常用的同音字
        top_n: 排名前N的字不替换（保护高频字，默认8，经过实机测试发现5仍然误伤如"欢迎→欢应""建议→建一"）
        """
        result = list(text)
        corrections = []
        
        for i, char in enumerate(text):
            if char not in self._char_rank:
                continue
            
            py, rank = self._char_rank[char]
            if rank < top_n:
                continue  # 已经是高频字，不动
            
            # 检查上下文——如果是常用词组的一部分，不替换
            context = text[max(0, i-2):i+3]
            if self._is_common_phrase(context, char):
                continue
            
            # 找更常用的同音字（跳过排名更低的）
            candidates = self._py_best.get(py, [])
            best = None
            for c in candidates:
                if c == char:
                    break  # 没有更高频的了
                # 上下文合理性检查
                if self._context_ok(text, i, c):
                    best = c
                    break
            
            if best and best != char:
                result[i] = best
                corrections.append(f"{char}→{best}")
        
        return ''.join(result), corrections
    
    def _context_ok(self, text, pos, candidate):
        """检查候选字在上下文中是否合理"""
        after = text[pos+1:pos+3] if pos+1 < len(text) else ""
        before = text[max(0,pos-2):pos]
        
        # "X一个" → 动词优先（笑一个、来一个）
        if after.startswith("一个") or after.startswith("一下"):
            # 优先动词：笑、说、看、听、唱、想
            verbs = "笑说看听唱想来去做打走跑叫喊"
            if candidate in verbs:
                return True
            if candidate not in verbs and self._char_rank.get(candidate, ("", 99))[1] == 0:
                return False  # 最高频字如"小"在这个语境不太对
        
        return True
    
    def _is_common_phrase(self, context, char):
        """简单常用词组保护"""
        for phrase in PROTECTED_PHRASES:
            if char in phrase and any(c in context for c in phrase if c != char):
                return True
        return False


# ============================================================
# 2. 词库验证器（master_dict 强制校验）
# ============================================================
import time  # 必须在类定义前导入

class DictValidator:
    """基于master_dict的词库验证器，ASR和TTS共用"""
    
    def __init__(self, dict_path=None):
        if dict_path is None:
            # 默认用翻译项目目录下的 master_dict.json
            dict_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "master_dict.json")
        
        self._dict = {}
        self._pinyin_map = {}  # word → pinyin
        self._pinyin_index = {}  # pinyin_str → [word1, word2, ...] (2-4字词组)
        self._char_pinyin_index = {}  # pinyin → [char1, char2, ...] (单字)
        
        if os.path.exists(dict_path):
            t0 = time.time()
            with open(dict_path, 'r', encoding='utf-8') as f:
                raw = json.load(f)
            for word, info in raw.items():
                self._dict[word] = info
                if isinstance(info, dict):
                    py = info.get("pinyin", "")
                else:
                    py = ""
                if py:
                    self._pinyin_map[word] = py
            print(f"[DictValidator] 加载了 {len(self._dict):,} 条词库，用时 {time.time()-t0:.1f}s")
            
            # 构建拼音索引（不调 pypinyin，纯查表）
            self._build_index()
        else:
            print(f"[DictValidator] 警告: {dict_path} 不存在！")
    
    def _build_index(self):
        """构建拼音→词索引（纯查表，不调 pypinyin）"""
        t0 = time.time()
        for word, info in self._dict.items():
            if not isinstance(info, dict):
                continue
            py = info.get("pinyin", "")
            if not py:
                continue
            if 2 <= len(word) <= 4:
                if py not in self._pinyin_index:
                    self._pinyin_index[py] = []
                self._pinyin_index[py].append(word)
            elif len(word) == 1:
                if py not in self._char_pinyin_index:
                    self._char_pinyin_index[py] = []
                self._char_pinyin_index[py].append(word)
        
        # 单字按频率排序
        for py in self._char_pinyin_index:
            self._char_pinyin_index[py].sort(
                key=lambda ch: self._dict.get(ch, {}).get("freq", 0), reverse=True
            )
        
        print(f"[DictValidator] 索引构建完成: {len(self._pinyin_index):,} 词组, {len(self._char_pinyin_index)} 单字组, 用时 {time.time()-t0:.1f}s")
    
    def contains(self, word):
        return word in self._dict
    
    def get_pinyin(self, word):
        return self._pinyin_map.get(word, "")

    def validate_text(self, text):
        """纯查表ASR校验：稳定错例表 → jieba分词 → 逐词查词库 → 未知词查同音词库"""
        try:
            pre_fixes = []
            for src, dst in KNOWN_PHRASE_FIXES.items():
                if src in text and self.contains(dst):
                    text = text.replace(src, dst)
                    pre_fixes.append(f"{src}→{dst}")
            words = list(jieba.cut(text))
            result = []
            fixes = pre_fixes[:]
            for w in words:
                if len(w) < 2 or w.isascii() or self.contains(w):
                    result.append(w)
                    continue
                # 未知词 → 查同音词表（纯查表，不调 pypinyin）
                fixed = self._lookup_homophone(w)
                if fixed and fixed != w:
                    result.append(fixed)
                    fixes.append(f"{w}→{fixed}")
                else:
                    # 逐字查
                    char_fixed = []
                    for ch in w:
                        if self.contains(ch) or ch.isascii() or ch in "，。！？、；：\"\"''（）…—":
                            char_fixed.append(ch)
                        else:
                            best = self._lookup_char_homophone(ch)
                            if best and best != ch:
                                char_fixed.append(best)
                                fixes.append(f"{ch}→{best}")
                            else:
                                char_fixed.append(ch)
                                fixes.append(f"!{ch}")
                    result.append("".join(char_fixed))
            return "".join(result), fixes
        except Exception as e:
            print(f"[DictValidator] validate error: {e}")
            return text, []
    
    def _lookup_homophone(self, word):
        """纯查表找同音词（用预构建的拼音→词索引）"""
        py = self._pinyin_map.get(word)
        if not py:
            # 逐字拼接拼音
            chars_py = []
            for ch in word:
                cp = self._pinyin_map.get(ch, "")
                if cp:
                    chars_py.append(cp)
                else:
                    return None
            py = " ".join(chars_py)
        candidates = self._pinyin_index.get(py, [])
        if candidates:
            return max(candidates, key=lambda w: self._dict.get(w, {}).get("freq", 0))
        return None
    
    def _lookup_char_homophone(self, char):
        """纯查表找同音高频字"""
        py = self._pinyin_map.get(char, "")
        if not py:
            return None
        candidates = self._char_pinyin_index.get(py, [])
        return candidates[0] if candidates else None


# ============================================================
# 3. ASR后处理主函数 + ASRPostProcessor 类
# ============================================================
def postprocess_asr(text, freq_corrector=None, dict_validator=None):
    """
    ASR后处理主函数：词频校正 → 词库验证
    返回: (processed_text, corrections_list)
    """
    corrections = []

    # 第一层：词频校正（默认关闭）
    # 中文会议 ASR 后处理只处理词级同音/近音，禁止单字词频替换（如“议→一”会误伤“提议”）。
    if freq_corrector and getattr(freq_corrector, "enabled", False):
        text, freq_fixes = freq_corrector.correct(text)
        if freq_fixes:
            corrections.extend([f"FREQ:{f}" for f in freq_fixes])
            print(f"[POST] 词频校正: {' '.join(freq_fixes)}")

    # 第二层：词库验证
    if dict_validator:
        text, dict_fixes = dict_validator.validate_text(text)
        if dict_fixes:
            corrections.extend([f"DICT:{f}" for f in dict_fixes])
            print(f"[POST] 词库验证: {' '.join(dict_fixes)}")
    
    return text, corrections


class ASRPostProcessor:
    """
    ASR后处理器封装类，供 asr_engine.VoiceRecorder 使用
    接口：process(text) -> (processed_text, corrections)

    原则：只做词级同音/稳定错例校验；单字词频纠错默认关闭，避免把正确词拆坏。
    """
    def __init__(self, dict_path=None):
        self.freq_corrector = FreqCorrector()
        self.freq_corrector.enabled = False
        self.dict_validator = DictValidator(dict_path)
        print(f"[ASRPostProcessor] 初始化完成：词级校验=启用，单字词频=关闭，词库={len(self.dict_validator._dict):,}条")
    
    def process(self, text):
        """
        后处理入口：词频校正 → 词库验证
        返回: (processed_text, corrections_list)
        """
        return postprocess_asr(text, freq_corrector=self.freq_corrector, dict_validator=self.dict_validator)


# ============================================================
# 测试
# ============================================================
if __name__ == "__main__":
    import sys
    sys.stdout = __import__('io').TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    
    print("测试 ASR 后处理...")
    
    # 加载词频校正器
    print("\n[1/2] 加载词频校正器...")
    fc = FreqCorrector()
    print(f"  词频表: {len(FREQ_TABLE)} 个拼音组")
    
    # 加载词库验证器（需要 master_dict.json）
    print("\n[2/2] 加载词库验证器...")
    dv = DictValidator()
    if dv._dict:
        print(f"  词库: {len(dv._dict):,} 条")
    else:
        print("  词库未加载，跳过词库验证测试")
        dv = None
    
    # 测试样例
    tests = [
        "王老三大哥孝一个",      # 孝→笑
        "你孝什么孝",            # 孝→笑
        "他很孝顺",              # 孝顺 → 保护不替换
        "这个效果不错",          # 效果 → 保护不替换
        "今天的是情很好",        # 是→事？ 情→不动
        "我想听你常一首歌",      # 常→唱
        "请你在说一遍",          # 在→再
    ]
    
    print("\n--- 后处理测试 ---")
    for t in tests:
        processed, corrections = postprocess_asr(t, freq_corrector=fc, dict_validator=dv)
        if corrections:
            print(f"  原文: {t}")
            print(f"  后处理: {processed}")
            print(f"  修正: {', '.join(corrections)}\n")
        else:
            print(f"  原文: {t}")
            print(f"  后处理: (不变)\n")
