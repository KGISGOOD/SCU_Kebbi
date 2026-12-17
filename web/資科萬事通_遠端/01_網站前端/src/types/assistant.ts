/**
 * 語音助理在互動流程中的狀態。
 *
 * idle：等待輸入；listening：收音中；processing：等待後端回答；
 * speaking：瀏覽器正在朗讀回答。
 */
export type AssistantStatus = 'idle' | 'listening' | 'processing' | 'speaking';

/** Avatar 使用 thinking，而控制器使用 processing，因此畫面狀態另外定義。 */
export type AvatarState = 'idle' | 'listening' | 'thinking' | 'speaking';

/** 集中描述首頁所有會隨互動改變的資料。 */
export type AssistantState = {
  /** 目前所處的互動階段。 */
  status: AssistantStatus;
  /** 最近一次辨識或輸入的問題。 */
  userQuestion: string;
  /** 控制問題泡泡是否仍在顯示時間內。 */
  isQuestionVisible: boolean;
  /** 畫面目前顯示的資科萬事通回答。 */
  answer: string;
  /** null 代表沒有錯誤，字串則交給 ErrorNotice 顯示。 */
  error: string | null;
};
