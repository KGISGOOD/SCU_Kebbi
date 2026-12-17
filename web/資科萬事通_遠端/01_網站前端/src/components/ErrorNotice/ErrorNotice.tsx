/** 顯示可關閉的錯誤提示；role="alert" 會讓輔助技術立即宣告內容。 */
export default function ErrorNotice({ message, onDismiss }: { message: string; onDismiss: () => void }) {
  return <div className="error-notice" role="alert"><span aria-hidden="true">!</span><p>{message}</p><button type="button" onClick={onDismiss} aria-label="關閉提示">×</button></div>;
}
