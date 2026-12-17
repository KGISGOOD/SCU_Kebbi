/** 後端處理中顯示的三點動畫；role="status" 提供無障礙狀態通知。 */
export default function LoadingIndicator() {
  return <div className="loading-indicator" role="status"><span>思考中</span><i /><i /><i /></div>;
}
